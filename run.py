import task
import trainer
import agent
import dataset
from common.registry import Registry
from common import interface
from common.utils import *
from utils.logger import *
from seed_manager import set_global_seed, emit_meta, hash_file
from preflight import validate as preflight_validate

def get_git_commit():
    try:
        import subprocess
        return subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None
import time
from datetime import datetime
import argparse


# parseargs
parser = argparse.ArgumentParser(description='Run Experiment')
parser.add_argument('--thread_num', type=int, default=4, help='number of threads')  # used in cityflow
parser.add_argument('--ngpu', type=str, default="-1", help='gpu to be used')  # choose gpu card
parser.add_argument('--prefix', type=str, default='test', help="the number of prefix in this running process")
parser.add_argument('--seed', type=int, default=None, help="seed for pytorch backend")
parser.add_argument('--debug', type=bool, default=True)
parser.add_argument('--interface', type=str, default="libsumo", choices=['libsumo','traci'], help="interface type") # libsumo(fast) or traci(slow)
parser.add_argument('--delay_type', type=str, default="apx", choices=['apx','real'], help="method of calculating delay") # apx(approximate) or real

parser.add_argument('-t', '--task', type=str, default="tsc", help="task type to run")
parser.add_argument('-a', '--agent', type=str, default="dqn", help="agent type of agents in RL environment")
parser.add_argument('-w', '--world', type=str, default="cityflow", choices=['cityflow','sumo'], help="simulator type")
parser.add_argument('-n', '--network', type=str, default="cityflow1x1", help="network name")
parser.add_argument('-d', '--dataset', type=str, default='onfly', help='type of dataset in training process')
parser.add_argument('--episodes_override', type=int, default=None, help='override trainer.episodes for quick smoke tests')
parser.add_argument('--steps_override', type=int, default=None, help='override trainer.steps (episode length)')
parser.add_argument('--route_tag', type=str, default=None, help='for MoST network: choose generated route variant tag (e.g., 200,240,280)')
parser.add_argument('--test_only', action='store_true', help='Run evaluation only (skip training)')
parser.add_argument('--load_episode', type=int, default=None, help='Episode index to load checkpoint for evaluation (e.g., 28 loads 28_*.pt)')
parser.add_argument('--load_model_path', type=str, default=None, help='Directory path to model checkpoints (containing <episode>_<rank>.pt) for evaluation')

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.ngpu

# Auto-detect SUMO world if user forgot -w sumo but network or files indicate SUMO
if args.world == 'cityflow' and (str(args.network).startswith('sumo_') or 'most' in str(args.network)):
    # Heuristic: treat as sumo scenario
    args.world = 'sumo'
    print(f"[AutoDetect] Setting world -> sumo for network '{args.network}'")

# Establish global seeding early (affects torch init etc.)
set_global_seed(args.seed)

logging_level = logging.INFO
if args.debug:
    logging_level = logging.DEBUG


class Runner:
    def __init__(self, pArgs):
        """
        instantiate runner object with processed config and register config into Registry class
        """
        self.config, self.duplicate_config = build_config(pArgs)
        self.config_registry()
        # Apply late CLI overrides for convenience (do not persist to file)
        if pArgs.episodes_override is not None:
            try:
                self.config['trainer']['episodes'] = pArgs.episodes_override
                print(f"[Runner] Overriding episodes -> {pArgs.episodes_override}")
            except Exception as e:
                print('[Runner] Failed to override episodes:', e)
        if pArgs.steps_override is not None:
            try:
                self.config['trainer']['steps'] = pArgs.steps_override
                print(f"[Runner] Overriding steps -> {pArgs.steps_override}")
            except Exception as e:
                print('[Runner] Failed to override steps:', e)
        # dynamic route variant selection for MoST
        try:
            if pArgs.route_tag and self.config.get('command',{}).get('network') == 'sumo_most':
                world_cfg = self.config.get('world',{})
                flow_file = world_cfg.get('flowFile','')
                # Expect pattern .../most_XXX.rou.xml
                if 'most_' in flow_file:
                    import re
                    new_flow = re.sub(r'most_\d+\.rou\.xml', f'most_{pArgs.route_tag}.rou.xml', flow_file)
                    if new_flow != flow_file:
                        self.config['world']['flowFile'] = new_flow
                        print(f"[Runner] Using route variant tag={pArgs.route_tag} -> {new_flow}")
        except Exception as e:
            print('[Runner] Failed to apply route_tag override:', e)
        # Apply test-only override at runtime without modifying yaml files
        try:
            if getattr(pArgs, 'test_only', False):
                # Ensure only test is executed
                self.config.setdefault('model', {})
                self.config['model']['train_model'] = False
                self.config['model']['test_model'] = True
                print('[Runner] test_only enabled -> train_model=False, test_model=True')
        except Exception as e:
            print('[Runner] Failed to apply test_only override:', e)

    def config_registry(self):
        """
        Register config into Registry class
        """

        interface.Command_Setting_Interface(self.config)
        interface.Logger_param_Interface(self.config)  # register logger path
        interface.World_param_Interface(self.config)
        if self.config['model'].get('graphic', False):
            param = Registry.mapping['world_mapping']['setting'].param
            if self.config['command']['world'] in ['cityflow', 'sumo']:
                roadnet_path = param['dir'] + param['roadnetFile']
            else:
                roadnet_path = param['road_file_addr']
            interface.Graph_World_Interface(roadnet_path)  # register graphic parameters in Registry class
        interface.Logger_path_Interface(self.config)
        # make output dir if not exist
        if not os.path.exists(Registry.mapping['logger_mapping']['path'].path):
            os.makedirs(Registry.mapping['logger_mapping']['path'].path)        
        interface.Trainer_param_Interface(self.config)
        interface.ModelAgent_param_Interface(self.config)

    def run(self):
        logger = setup_logging(logging_level)
        self.trainer = Registry.mapping['trainer_mapping']\
            [Registry.mapping['command_mapping']['setting'].param['task']](logger)
        self.task = Registry.mapping['task_mapping']\
            [Registry.mapping['command_mapping']['setting'].param['task']](self.trainer)
        # Emit meta provenance file (after config merge, before training)
        try:
            meta_dir = os.path.join(Registry.mapping['logger_mapping']['path'].path, 'meta')
            os.makedirs(meta_dir, exist_ok=True)
            world_setting = Registry.mapping['world_mapping']['setting'].param
            roadnet = world_setting.get('roadnetFile')
            flow = world_setting.get('flowFile')
            dir_root = world_setting.get('dir')
            net_path = os.path.join(dir_root, roadnet) if roadnet else None
            flow_path = os.path.join(dir_root, flow) if flow else None
            # SUMO combined cfg (e.g. most.sumocfg) if present
            sumocfg_rel = world_setting.get('combined_file') or world_setting.get('combinedFile')
            sumocfg_path = os.path.join(dir_root, sumocfg_rel) if sumocfg_rel else None
            # Primary agent/model yaml path (task/agent config)
            agent_cfg_path = os.path.join('./configs', args.task, f'{args.agent}.yml')
            # Collect fingerprints (role, path, sha256) for core artefacts
            fingerprints = []
            def _add_fp(role, path):
                if not path: return
                try:
                    if os.path.exists(path):
                        fingerprints.append({
                            'role': role,
                            'path': os.path.abspath(path),
                            'sha256': hash_file(path)
                        })
                    else:
                        fingerprints.append({
                            'role': role,
                            'path': os.path.abspath(path),
                            'sha256': None,
                            'missing': True
                        })
                except Exception as _e:  # never fail provenance gathering
                    fingerprints.append({
                        'role': role,
                        'path': os.path.abspath(path),
                        'sha256': None,
                        'error': str(_e)
                    })
            _add_fp('network_roadnet', net_path)
            _add_fp('route_file', flow_path)
            _add_fp('sumo_combined_cfg', sumocfg_path)
            _add_fp('agent_yaml', agent_cfg_path)
            _add_fp('runner_script', __file__)
            # Include seed manager & preflight (core reproducibility logic)
            _add_fp('seed_manager', os.path.join(os.path.dirname(__file__), 'seed_manager.py'))
            _add_fp('preflight_module', os.path.join(os.path.dirname(__file__), 'preflight.py'))
            preflight_report = preflight_validate(self.config, world_setting, route_tag=args.route_tag)
            meta = {
                'git_commit': get_git_commit() if 'get_git_commit' in globals() else None,
                'seed': args.seed,
                'network': Registry.mapping['command_mapping']['setting'].param['network'],
                'agent': Registry.mapping['command_mapping']['setting'].param['agent'],
                'world': Registry.mapping['command_mapping']['setting'].param['world'],
                'net_hash': hash_file(net_path) if net_path and os.path.exists(net_path) else None,
                'route_hash': hash_file(flow_path) if flow_path and os.path.exists(flow_path) else None,
                'sumocfg_hash': hash_file(sumocfg_path) if sumocfg_path and os.path.exists(sumocfg_path) else None,
                'config_trainer': self.config.get('trainer', {}),
                'config_model': self.config.get('model', {}),
                'route_tag': args.route_tag,
                'fingerprints': fingerprints,
                'preflight': preflight_report,
            }
            emit_meta(os.path.join(meta_dir, 'run_meta.json'), meta)
            # Also emit a dedicated lightweight hashes file for quick diffing
            try:
                with open(os.path.join(meta_dir, 'file_hashes.json'), 'w') as fh:
                    import json
                    json.dump({ fp['role']: fp.get('sha256') for fp in fingerprints }, fh, indent=2, sort_keys=True)
            except Exception as _e:  # non-fatal
                logger.warning(f"Failed writing file_hashes.json: {_e}")
            if preflight_report['errors']:
                logger.warning(f"Preflight errors detected: {preflight_report['errors']}")
        except Exception as e:
            logger.warning(f"Failed to write meta file or run preflight: {e}")
        start_time = time.time()
        self.task.run()
        logger.info(f"Total time taken: {time.time() - start_time}")


if __name__ == '__main__':
    test = Runner(args)
    test.run()

