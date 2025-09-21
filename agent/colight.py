from . import RLAgent
from common.registry import Registry
import numpy as np
import os
import random
from collections import OrderedDict, deque
import gym

from generator.lane_vehicle import LaneVehicleGenerator
from generator.intersection_phase import IntersectionPhaseGenerator
import torch
from torch import nn
import torch.nn.functional as F
import torch_scatter
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_

from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data, Batch
from torch_geometric.utils import add_self_loops


@Registry.register_model('colight')
class CoLightAgent(RLAgent):
    #  TODO: test multiprocessing effect on agents or need deep copy here
    def __init__(self, world, rank):
        super().__init__(world, world.intersection_ids[rank])
        """
        multi-agents in one model-> modify self.action_space, self.reward_generator, self.ob_generator here
        """
        #  general setting of world and model structure
        # TODO: different phases matching
        self.buffer_size = Registry.mapping['trainer_mapping']['setting'].param['buffer_size']
        self.replay_buffer = deque(maxlen=self.buffer_size)

        # Graph structure (may be absent if model.graphic=False). Provide fallback.
        graph_reg = Registry.mapping['world_mapping'].get('graph_setting') if 'world_mapping' in Registry.mapping else None
        fallback_used = False
        if graph_reg is not None and hasattr(graph_reg, 'graph'):
            self.graph = graph_reg.graph
        else:
            # Fallback: identity self-loop graph over intersections
            fallback_used = True
            node_id2idx = {}
            sparse_edges = []
            for idx, inter in enumerate(self.world.intersections):
                node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
                node_id2idx[node_id] = idx
                sparse_edges.append([idx, idx])  # self loop only
            self.graph = {
                'node_id2idx': node_id2idx,
                'sparse_adj': np.array(sparse_edges, dtype=np.int64)
            }
            print('[CoLight] Fallback graph constructed (self-loops only).')
        self.world = world
        self.sub_agents = len(self.world.intersections)
        # TODO: support dynamic graph later
        self.edge_idx = torch.tensor(self.graph['sparse_adj'].T, dtype=torch.long)  # source -> target
        if fallback_used:
            if self.edge_idx.ndim != 2 or self.edge_idx.shape[0] != 2:
                # ensure correct shape (2,E)
                self.edge_idx = self.edge_idx.T

        # Build index mapping between world order and graph order
        # graph_idx_for_world[i_world] = graph_idx of that intersection
        idx_pairs = []  # (graph_idx, world_idx)
        for w_idx, inter in enumerate(self.world.intersections):
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            g_idx = self.graph['node_id2idx'][node_id]
            idx_pairs.append((g_idx, w_idx))
        idx_pairs_sorted = sorted(idx_pairs, key=lambda x: x[0])
        self.graph_to_world_idx = np.array([w for g, w in idx_pairs_sorted], dtype=np.int64)
        self.world_to_graph_idx = np.array([g for g, w in sorted(idx_pairs, key=lambda x: x[1])], dtype=np.int64)

        #  model parameters
        self.phase = Registry.mapping['model_mapping']['setting'].param['phase']
        self.one_hot = Registry.mapping['model_mapping']['setting'].param['one_hot']
        self.model_dict = Registry.mapping['model_mapping']['setting'].param
        # reward objective (queue|delay|hybrid) with validation
        self.objective = self.model_dict.get('objective', 'queue')
        allowed_obj = {'queue', 'delay', 'hybrid'}
        if self.objective not in allowed_obj:
            print(f"[CoLight] Unknown objective '{self.objective}' defaulting to 'queue'")
            self.objective = 'queue'
        # scaling factor for queue based reward to preserve legacy magnitude
        self.queue_scale = self.model_dict.get('queue_scale', 12)
        # hybrid weights (alpha for queue, (1-alpha) for delay) if hybrid selected
        self.hybrid_alpha = self.model_dict.get('hybrid_alpha', 0.7)

        #  get generator for CoLightAgent
        observation_generators = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = LaneVehicleGenerator(self.world, inter, ['lane_count'], in_only=True, average=None)
            observation_generators.append((node_idx, tmp_generator))
        # ensure generator order matches graph node order
        self.ob_generator = sorted(observation_generators, key=lambda x: x[0])

        #  get reward generator for CoLightAgent
        rewarding_generators = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = LaneVehicleGenerator(self.world, inter, ["lane_waiting_count"],
                                                 in_only=True, average='all', negative=True)
            rewarding_generators.append((node_idx, tmp_generator))
        self.reward_generator = sorted(rewarding_generators, key=lambda x: x[0])

        #  get queue generator for CoLightAgent
        queues = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = LaneVehicleGenerator(self.world, inter, ["lane_waiting_count"], 
                                                 in_only=True, negative=False)
            queues.append((node_idx, tmp_generator))
        self.queue = sorted(queues, key=lambda x: x[0])

        #  get delay generator for CoLightAgent
        delays = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = LaneVehicleGenerator(self.world, inter, ["lane_delay"], 
                                                 in_only=True, average="all", negative=False)
            delays.append((node_idx, tmp_generator))
        self.delay = sorted(delays, key=lambda x: x[0])

        #  phase generator
        phasing_generators = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = IntersectionPhaseGenerator(self.world, inter, ['phase'],
                                                       targets=['cur_phase'], negative=False)
            phasing_generators.append((node_idx, tmp_generator))
        self.phase_generator = sorted(phasing_generators, key=lambda x: x[0])

        # Align phase lengths to graph node order so masking matches model input ordering
        phase_len_pairs = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            phase_len_pairs.append((node_idx, len(inter.phases)))
        self.phase_lengths = np.array([pl for _, pl in sorted(phase_len_pairs, key=lambda x: x[0])])
        # Also keep phase lengths in world order for environment-facing actions
        self.phase_lengths_world = np.array([len(inter.phases) for inter in self.world.intersections])
        self.action_space = gym.spaces.Discrete(max(self.phase_lengths))
        min_ob_length = max([ob[1].ob_length for ob in self.ob_generator])
        if self.phase:
            # TODO: irregular ob and phase in the future
            if self.one_hot:
                self.ob_length = min_ob_length + len(self.world.intersections[0].phases)
            else:
                self.ob_length = min_ob_length + 1
        else:
            self.ob_length = min_ob_length

        self.get_attention = Registry.mapping['logger_mapping']['setting'].param['attention']
        # train parameters
        self.rank = rank
        self.gamma = Registry.mapping['model_mapping']['setting'].param['gamma']
        self.grad_clip = Registry.mapping['model_mapping']['setting'].param['grad_clip']
        self.epsilon = Registry.mapping['model_mapping']['setting'].param['epsilon']
        self.epsilon_decay = Registry.mapping['model_mapping']['setting'].param['epsilon_decay']
        self.epsilon_min = Registry.mapping['model_mapping']['setting'].param['epsilon_min']
        self.learning_rate = Registry.mapping['model_mapping']['setting'].param['learning_rate']
        self.vehicle_max = Registry.mapping['model_mapping']['setting'].param['vehicle_max']
        self.batch_size = Registry.mapping['model_mapping']['setting'].param['batch_size']

        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_network()
        self.criterion = nn.MSELoss(reduction='mean')
        self.optimizer = optim.RMSprop(self.model.parameters(),
                                       lr=self.learning_rate,
                                       alpha=0.9, centered=False, eps=1e-7)

    def reset(self):
        observation_generators = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = LaneVehicleGenerator(self.world, inter, ['lane_count'], in_only=True, average=None)
            observation_generators.append((node_idx, tmp_generator))
        self.ob_generator = sorted(observation_generators, key=lambda x: x[0])

        #  get reward generator for CoLightAgent
        rewarding_generators = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = LaneVehicleGenerator(self.world, inter, ["lane_waiting_count"],
                                                 in_only=True, average='all', negative=True)
            rewarding_generators.append((node_idx, tmp_generator))
        self.reward_generator = sorted(rewarding_generators, key=lambda x: x[0])

        #  phase generator
        phasing_generators = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = IntersectionPhaseGenerator(self.world, inter, ['phase'],
                                                       targets=['cur_phase'], negative=False)
            phasing_generators.append((node_idx, tmp_generator))
        self.phase_generator = sorted(phasing_generators, key=lambda x: x[0])

        # queue metric
        queues = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = LaneVehicleGenerator(self.world, inter, ["lane_waiting_count"], 
                                                 in_only=True, negative=False)
            queues.append((node_idx, tmp_generator))
        self.queue = sorted(queues, key=lambda x: x[0])

        # delay metric
        delays = []
        for inter in self.world.intersections:
            node_id = inter.id if 'GS_' not in inter.id else inter.id[3:]
            node_idx = self.graph['node_id2idx'][node_id]
            tmp_generator = LaneVehicleGenerator(self.world, inter, ["lane_delay"], 
                                                 in_only=True, average="all", negative=False)
            delays.append((node_idx, tmp_generator))
        self.delay = sorted(delays, key=lambda x: x[0])

    def get_ob(self):
        x_obs = []  # sub_agents * lane_nums,
        for i in range(len(self.ob_generator)):
            ob = self.ob_generator[i][1].generate()/ self.vehicle_max
            ob = np.pad(ob, (0, self.ob_length - ob.shape[-1] ))
            x_obs.append(ob)
            
        x_obs = np.array(x_obs, dtype=np.float32)
        return x_obs

    def get_reward(self):
        # waiting count (negative values from generator since negative=True above)
        waiting_neg = []
        for i in range(len(self.reward_generator)):
            waiting_neg.append(self.reward_generator[i][1].generate())
        waiting_neg = np.squeeze(np.array(waiting_neg, dtype=np.float32))  # already <= 0

        if self.objective == 'queue':
            return waiting_neg * self.queue_scale

        # delay (positive); convert to negative for minimization objective
        if self.objective == 'delay':
            delays = []
            for i in range(len(self.delay)):
                delays.append(self.delay[i][1].generate())
            delays = np.squeeze(np.array(delays, dtype=np.float32))
            return -delays

        if self.objective == 'hybrid':
            delays = []
            for i in range(len(self.delay)):
                delays.append(self.delay[i][1].generate())
            delays = np.squeeze(np.array(delays, dtype=np.float32))
            # combine: alpha * queue_component + (1-alpha) * delay_component
            # queue_component already negative; delay needs negative sign
            return self.hybrid_alpha * waiting_neg * self.queue_scale - (1 - self.hybrid_alpha) * delays

        # fallback
        return waiting_neg * self.queue_scale

    def get_phase(self):
        # TODO: test phase output onehot/int
        phase = []  # sub_agents
        for i in range(len(self.phase_generator)):
            phase.append((self.phase_generator[i][1].generate()))
        phase = (np.concatenate(phase)).astype(np.int8)
        # phase = np.concatenate(phase, dtype=np.int8)
        return phase

    def get_queue(self):
        """
        get delay of intersection
        return: value(one intersection) or [intersections,](multiple intersections)
        """
        queue = []
        for item in self.queue:
            item = item[1].generate()
            item = np.pad(item, (0, self.ob_length - item.shape[-1]))
            queue.append(item)
            
        tmp_queue = np.squeeze(np.array(queue, dtype=np.float32))
        queue = np.sum(tmp_queue, axis=1 if len(tmp_queue.shape)==2 else 0)
        return queue

    def get_delay(self):
        delay = []
        for i in range(len(self.delay)):
            delay.append((self.delay[i][1].generate()))
        delay = np.squeeze(np.array(delay, dtype=np.float32))
        return delay # [intersections,]

    def get_action(self, ob, phase, test=False):
        """
        input are np.array here
        # TODO: support irregular input in the future
        :param ob: [agents, ob_length] -> [batch, agents, ob_length]
        :param phase: [agents] -> [batch, agents]
        :param test: boolean, exploit while training and determined while testing
        :return: [batch, agents] -> action taken by environment
        """
        if not test:
            if np.random.rand() <= self.epsilon:
                return self.sample()
        observation = torch.tensor(ob, dtype=torch.float32)
        edge = self.edge_idx
        dp = Data(x=observation, edge_index=edge)
        # TODO: not phase not used

        if self.get_attention:
            # TODO: collect attention matrix later
            actions = self.model(x=dp.x, edge_index=dp.edge_index, train=False)
            att = None
            actions = actions.clone().detach().numpy()
            # action = np.argmax(actions, axis=1)
            action_list = []
            for action_vec, phase_length in zip(actions, self.phase_lengths):
                action_list.append(np.argmax(action_vec[0:phase_length]))
            # action = np.clip(action, 0, self.phase_lengths - 1)
            action_graph_order = np.array(action_list)
            # reorder actions back to world order
            action = np.empty_like(action_graph_order)
            action[self.graph_to_world_idx] = action_graph_order
            # action = np.clip(action, 0, self.phase_lengths - 1)
            return action, att  # [batch, agents], [batch, agents, nv, neighbor]
        else:
            actions = self.model(x=dp.x, edge_index=dp.edge_index, train=False)
            actions = actions.clone().detach().numpy()
            
            action_list = []
            for action_vec, phase_length in zip(actions, self.phase_lengths):
                action_list.append(np.argmax(action_vec[0:phase_length]))
            # action = np.clip(action, 0, self.phase_lengths - 1)
            action_graph_order = np.array(action_list)
            action = np.empty_like(action_graph_order)
            action[self.graph_to_world_idx] = action_graph_order
            
            return action  # [batch, agents] TODO: check here

    def sample(self):
        action = np.random.randint(0, self.action_space.n, self.sub_agents)
        # clip using world-order phase lengths because environment expects world order
        action = np.clip(action, 0, self.phase_lengths_world - 1)
        return action

    def _build_model(self):
        model = ColightNet(self.ob_length, self.action_space.n, self.phase_lengths, **self.model_dict)
        return model

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards, obs, cur_phase, done, key):
        self.replay_buffer.append((key, (last_obs, last_phase, actions, rewards, obs, cur_phase)))

    def _batchwise(self, samples):
        # load onto tensor

        batch_list = []
        batch_list_p = []
        actions = []
        rewards = []
        for item in samples:
            dp = item[1]
            state = torch.tensor(dp[0], dtype=torch.float32)
            batch_list.append(Data(x=state, edge_index=self.edge_idx))

            state_p = torch.tensor(dp[4], dtype=torch.float32)
            batch_list_p.append(Data(x=state_p, edge_index=self.edge_idx))
            rewards.append(dp[3])
            actions.append(dp[2])
        batch_t = Batch.from_data_list(batch_list)
        batch_tp = Batch.from_data_list(batch_list_p)
        # TODO reshape slow warning
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32)
        actions = torch.tensor(np.array(actions), dtype=torch.long)
        if self.sub_agents > 1:
            rewards = rewards.view(rewards.shape[0] * rewards.shape[1])
            actions = actions.view(actions.shape[0] * actions.shape[1])  # TODO: check all dimensions here
        # rewards = rewards.view(rewards.shape[0] * rewards.shape[1])
        # actions = torch.tensor(np.array(actions), dtype=torch.long)
        # actions = actions.view(actions.shape[0] * actions.shape[1])  # TODO: check all dimensions here

        return batch_t, batch_tp, rewards, actions

    def train(self):
        samples = random.sample(self.replay_buffer, self.batch_size)
        b_t, b_tp, rewards, actions = self._batchwise(samples)

        out = self.target_model(x=b_tp.x, edge_index=b_tp.edge_index, train=False)
        target = rewards + self.gamma * torch.max(out, dim=1)[0]
        target_f = self.model(x=b_t.x, edge_index=b_t.edge_index, train=False)

        for i, action in enumerate(actions):
            target_f[i][action] = target[i]
        loss = self.criterion(self.model(x=b_t.x, edge_index=b_t.edge_index, train=True), target_f)
        self.optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return loss.clone().detach().numpy()

    def update_target_network(self):
        weights = self.model.state_dict()
        self.target_model.load_state_dict(weights)

    def load_model(self, e):
        model_name = os.path.join(Registry.mapping['logger_mapping']['path'].path,
                                'model', f'{e}_{self.rank}.pt')
        self.model.load_state_dict(torch.load(model_name))
        self.target_model.load_state_dict(torch.load(model_name))

    def save_model(self, e):
        path = os.path.join(Registry.mapping['logger_mapping']['path'].path, 'model')
        if not os.path.exists(path):
            os.makedirs(path)
        model_name = os.path.join(path, f'{e}_{self.rank}.pt')
        torch.save(self.target_model.state_dict(), model_name)


class ColightNet(nn.Module):
    def __init__(self, input_dim, output_dim, phase_lengths, **kwargs):
        super(ColightNet, self).__init__()
        self.model_dict = kwargs
        self.batch_size = self.model_dict['batch_size']
        self.action_space = gym.spaces.Discrete(output_dim)
        self.features = input_dim
        self.module_list = nn.ModuleList()
        self.embedding_MLP = Embedding_MLP(self.features, layers=self.model_dict.get('NODE_EMB_DIM'))
        for i in range(self.model_dict.get('N_LAYERS')):
            block = MultiHeadAttModel(d=self.model_dict.get('INPUT_DIM')[i],
                                      dv=self.model_dict.get('NODE_LAYER_DIMS_EACH_HEAD')[i],
                                      d_out=self.model_dict.get('OUTPUT_DIM')[i],
                                      nv=self.model_dict.get('NUM_HEADS')[i],
                                      suffix=i)
            self.module_list.append(block)
        output_dict = OrderedDict()

        if len(self.model_dict['OUTPUT_LAYERS']) != 0:
            # TODO: dubug this branch
            for l_idx, l_size in enumerate(self.model_dict['OUTPUT_LAYERS']):
                name = f'output_{l_idx}'
                if l_idx == 0:
                    h = nn.Linear(block.d_out, l_size)
                else:
                    h = nn.Linear(self.model_dict.get('OUTPUT_LAYERS')[l_idx - 1], l_size)
                output_dict.update({name: h})
                name = f'relu_{l_idx}'
                output_dict.update({name: nn.ReLU})
            out = nn.Linear(self.model_dict['OUTPUT_LAYERS'][-1], self.action_space.n)
        else:
            out = nn.Linear(block.d_out, self.action_space.n)
        name = f'output'
        output_dict.update({name: out})
        
        # make mask
        unpadded_phase_mask = [torch.ones(length, dtype=torch.bool) for length in phase_lengths]
        phase_mask = torch.nn.utils.rnn.pad_sequence(unpadded_phase_mask, batch_first=True)
        mask_layer = MaskedOutput(mask=phase_mask, batch_size=self.batch_size, action_space=self.action_space)
        output_dict.update({'out_mask': mask_layer})

        self.output_layer = nn.Sequential(output_dict)

    def forward(self, x, edge_index, train=True):
        h = self.embedding_MLP.forward(x, train)
        # TODO: implement att

        if train:
            for mdl in self.module_list:
                h = mdl.forward(h, edge_index, train)
            h = self.output_layer(h)
        else:
            with torch.no_grad():
                for mdl in self.module_list:
                    h = mdl.forward(h, edge_index, train)
                h = self.output_layer(h)
        return h

class MaskedOutput(nn.Module):
    def __init__(self, mask, batch_size, action_space):
        super(MaskedOutput, self).__init__()
        self.batch_size = batch_size
        self.mask = mask
        self.action_space = action_space

    def forward(self, x):
        # Apply the mask to the output
        # x = torch.exp(x)
        masked_output = x.reshape(-1 ,self.mask.shape[0], self.action_space.n) * self.mask
        masked_output = masked_output.reshape(-1, self.mask.shape[-1])
        return masked_output

class Embedding_MLP(nn.Module):
    def __init__(self, in_size, layers):
        super(Embedding_MLP, self).__init__()
        constructor_dict = OrderedDict()
        for l_idx, l_size in enumerate(layers):
            name = f"node_embedding_{l_idx}"
            if l_idx == 0:
                h = nn.Linear(in_size, l_size)
                constructor_dict.update({name: h})
            else:
                h = nn.Linear(layers[l_idx - 1], l_size)
                constructor_dict.update({name: h})
            name = f"n_relu_{l_idx}"
            constructor_dict.update({name: nn.ReLU()})
        self.embedding_node = nn.Sequential(constructor_dict)

    def _forward(self, x):
        x = self.embedding_node(x)
        return x

    def forward(self, x, train=True):
        if train:
            return self._forward(x)
        else:
            with torch.no_grad():
                return self._forward(x)


class MultiHeadAttModel(MessagePassing):
    """
    inputs:
        In_agent [bacth,agents,128]
        In_neighbor [agents, neighbor_num]
        l: number of neighborhoods (in my code, l=num_neighbor+1,because l include itself)
        d: dimension of agents's embedding
        dv: dimension of each head
        dout: dimension of output
        nv: number of head (multi-head attention)
    output:
        -hidden state: [batch,agents,32]
        -attention: [batch,agents,neighbor]
    """
    def __init__(self, d, dv, d_out, nv, suffix):
        super(MultiHeadAttModel, self).__init__(aggr='add')
        self.d = d
        self.dv = dv
        self.d_out = d_out
        self.nv = nv
        self.suffix = suffix
        # target is center
        self.W_target = nn.Linear(d, dv * nv)
        self.W_source = nn.Linear(d, dv * nv)
        self.hidden_embedding = nn.Linear(d, dv * nv)
        self.out = nn.Linear(dv, d_out)
        self.att_list = []
        self.att = None

    def _forward(self, x, edge_index):
        # TODO: test batch is shared or not

        # x has shape [N, d], edge_index has shape [E, 2]
        edge_index, _ = add_self_loops(edge_index=edge_index)
        aggregated = self.propagate(x=x, edge_index=edge_index)  # [16, 16]
        out = self.out(aggregated)
        out = F.relu(out)  # [ 16, 128]
        #self.att = torch.tensor(self.att_list)
        return out

    def forward(self, x, edge_index, train=True):
        if train:
            return self._forward(x, edge_index)
        else:
            with torch.no_grad():
                return self._forward(x, edge_index)

    def message(self, x_i, x_j, edge_index):
        h_target = F.relu(self.W_target(x_i))
        h_target = h_target.view(h_target.shape[:-1][0], self.nv, self.dv)
        agent_repr = h_target.permute(1, 0, 2)

        h_source = F.relu(self.W_source(x_j))
        h_source = h_source.view(h_source.shape[:-1][0], self.nv, self.dv)

        neighbor_repr = h_source.permute(1, 0, 2)  # [nv, E, dv]
        index = edge_index[1]  # which is target

        e_i = torch.mul(agent_repr, neighbor_repr).sum(-1)  # [5, 64]
        max_node = torch_scatter.scatter_max(e_i, index=index)[0]  # [5, 16]
        max_i = max_node.index_select(1, index=index)  # [5, 64]
        ec_i = torch.add(e_i, -max_i)
        ecexp_i = torch.exp(ec_i)
        norm_node = torch_scatter.scatter_sum(ecexp_i, index=index)  # [5, 16]
        normst_node = torch.add(norm_node, 1e-12)  # [5, 16]
        normst_i = normst_node.index_select(1, index)  # [5, 64]

        alpha_i = ecexp_i / normst_i  # [5, 64]
        alpha_i_expand = alpha_i.repeat(self.dv, 1, 1)
        alpha_i_expand = alpha_i_expand.permute((1, 2, 0))  # [5, 64, 16]

        hidden_neighbor = F.relu(self.hidden_embedding(x_j))
        hidden_neighbor = hidden_neighbor.view(hidden_neighbor.shape[:-1][0], self.nv, self.dv)
        hidden_neighbor_repr = hidden_neighbor.permute(1, 0, 2)  # [5, 64, 16]
        out = torch.mul(hidden_neighbor_repr, alpha_i_expand).mean(0)

        # TODO: attention ouput in the future
        # self.att_list.append(alpha_i)  # [64, 16]
        return out

    def get_att(self):
        if self.att is None:
            print('invalid att')
        return self.att
