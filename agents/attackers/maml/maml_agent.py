# ------------------------------------------------------------
#   Title: maml_agent.py
#   Purpose: To train a single maml agent with multiple tasks (env) 
# ------------------------------------------------------------ 
import sys 
import logging
import mlflow
import argparse
import numpy as np
import matplotlib.pyplot as plt
import time
import socket
import torch 
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from os import path, makedirs
from random import choice
from netaddr import IPNetwork
from netaddr import IPAddress as IP
from collections import deque
from AIDojoCoordinator.game_components import Action, ActionType, Observation, AgentStatus, GameState
from NetSecGameAgents.agents.base_agent import BaseAgent
from NetSecGameAgents.agents.agent_utils import generate_valid_actions
from NetSecGameAgents.agents.attackers.random.random_agent import RandomAttackerAgent
from NetSecGameAgents.agents.attackers.q_learning.q_agent import QAgent

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Save output to both terminal and file
class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()


log_filename = f"maml_agent_log.txt"
sys.stdout = Logger(log_filename)

class PolicyNetwork(nn.Module):
    # Input: observations (state: 11D vector (source:3, target:5, global:3) )
    # Output: probability distribution over 5 actions (ScanNetwork, FindServices, FindData, ExploitService, ExfiltrateData)
    def __init__(self, input_dim=12, hidden_dim=(64,64), output_dim=5):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim[0])
        self.fc2 = nn.Linear(hidden_dim[0], hidden_dim[1])
        self.fc3 = nn.Linear(hidden_dim[1], output_dim)

    def forward(self, x, params=None):
        if params is None:
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            logits = self.fc3(x)

        else:
            x = F.relu(F.linear(x, params['fc1.weight'], params['fc1.bias']))
            x = F.relu(F.linear(x, params['fc2.weight'], params['fc2.bias']))
            logits = F.linear(x, params['fc3.weight'], params['fc3.bias'])

        return logits


# Model Agnostic Meta Learning agent
class MAMLAgent(BaseAgent):

    def __init__(self, host, port, role, policy, inner_lr, outer_lr, inner_steps, max_steps, num_meta_batches, meta_batch_size, test_batch_size):
        super().__init__(host, port, role)
        self.policy = policy
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.inner_steps = inner_steps
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.outer_lr)
        self.max_steps = max_steps 
        self.num_meta_batches = num_meta_batches    # [meta_batch_size, test_batch_size] * num_meta_batches
        self.meta_batch_size = meta_batch_size
        self.test_batch_size = test_batch_size
        self.gamma = 0.99  # Discount factor
        self._cached_initial_obs = None # cached observation for using same env.
    
    # Source Node Features: currently controlling node
    def get_source_features(self, state: GameState, source: IP) -> list:
        num_services_discovered_on_source = len(state.known_services.get(source, [])) # How much we know about this node. 
        
        networks = [IPNetwork(str(net)) for net in state.known_networks]
        source_in_known_network = int(any(str(source) in net for net in networks))  # Indicates whether the agent knows the subnet this source belongs to
        
        # How “central” the current source is in the known graph.
        _, _, graph_edges, index_to_node = state.as_graph
        node_to_index = {node: idx for idx, node in index_to_node.items()}
        source_idx = node_to_index.get(source)  # to look up the graph index for source IP 

        if source_idx is None:
            reachable_ratio = 0
        else: # Breadth-First Search to count how many discovered nodes are reachable from the current source node
            # build adjacency list
            # adjacency = {i: [] for i in range(len(index_to_node))}
            # for u, v in graph_edges:
            #     adjacency[u].append(v)

            from collections import defaultdict
            adjacency = defaultdict(list)
            for u, v in graph_edges:
                adjacency[u].append(v)


            # Breadth-First Search from source_idx
            visited = set()
            queue = deque([source_idx])
            while queue:
                current = queue.popleft()
                if current not in visited:
                    visited.add(current)
                    queue.extend(adjacency[current])
            reachable_ratio = len(visited) / (len(state.known_hosts) + 1e-5)

        source_features = [
            num_services_discovered_on_source,
            source_in_known_network,
            reachable_ratio     
        ]
        return source_features
    # --------------------------------------------------------------------------------------------------
    # Target Node Features: A previously discovered node the agent is trying to access/own/exploit
    def get_target_features(self, state: GameState, target: IP, source: IP) -> list:
        is_compromised = int(target in state.controlled_hosts)  # Whether the agent already owns this node
        num_services_discovered_on_target = len(state.known_services.get(target, [])) # How much we know about this node's services
        has_known_data = int(target in state.known_data and len(state.known_data[target]) > 0)  # Whether the agent has discovered data on this node
        is_blocked_from_source = int(source in state.known_blocks.get(target, set())) # Whether the target is blocked from the current source
        
        # How connected the target is in the partial known topology
        _, _, graph_edges, index_to_node = state.as_graph
        node_to_index = {node: idx for idx, node in index_to_node.items()} 
        target_idx = node_to_index.get(target) # to look up the graph index for target IP 
        if target_idx is None:
            degree_in_discovery_graph = 0
        else:  # Count how many edges involve this target node
            degree_in_discovery_graph = sum(1 for u, v in graph_edges if target_idx in (u, v)) 
        
        # Agent's stage of target node
        scanned      = int(target in state.known_hosts)          # ScanNetwork done?
        services     = int(len(state.known_services.get(target, [])) > 0)  # FindServices done? 0 or 1, no matter how many services
        exploited    = int(target in state.controlled_hosts)     # ExploitService done?
        data_found   = int(len(state.known_data.get(target, [])) > 0) # 0 or 1
        # now build an ordered stage 
        if   not scanned:            stage = 0
        elif not services:           stage = 1
        elif not exploited:          stage = 2
        elif not data_found:         stage = 3
        else:                        stage = 4
        # stage_one_hot = [int(stage == i) for i in range(5)]   # Let's do this if policy don't works.

        target_features = [
            stage/4, 
            is_compromised,
            num_services_discovered_on_target,
            has_known_data,
            is_blocked_from_source,
            degree_in_discovery_graph
        ]

        return target_features
    # --------------------------------------------------------------------------------------------------
    # Global Features: From the environment and agent's view
    def get_global_features(self, state: GameState, source: IP) -> list:
        # Progress: How much progress the agent has made in compromising discovered nodes.
        num_owned_nodes = len(state.controlled_hosts)
        num_discovered_nodes = len(state.known_hosts)
        owned_ratio = num_owned_nodes / (num_discovered_nodes + 1e-5) 

        # Get discovery graph info
        _, _, graph_edges, index_to_node = state.as_graph
        num_nodes = len(index_to_node)
        num_edges = len(graph_edges) // 2  # Edges are bidirectional 

        # How connected the discovered network is. (Average number of edges per node)
        avg_degree = (2 * num_edges) / (num_nodes + 1e-5)

        # Edge density normalized over all possible connections.
        graph_density = (2 * num_edges) / (num_nodes * (num_nodes - 1) + 1e-5)

        global_features = [
            owned_ratio,
            avg_degree,
            graph_density
        ]
        return global_features
    # -------------------------------------------------------------------------------------------------
    # -------------------------------------------------------------------------------------------------
    # Full State Vector Builder for MAML Policy
    def build_state_vector(self, state: GameState, source: IP, target: IP, action) -> list:
        """
        Concatenates source, target, and global features into a single flat state vector.
        This is used as input to the policy network.
        """
        source_features = self.get_source_features(state, source)
        if action.action_type == ActionType.ExfiltrateData: 
            # Change src and tgt since we are moving data from src to tgt.
            target_features = self.get_target_features(state, source, target) 
        else:     
            target_features = self.get_target_features(state, target, source)
        global_features = self.get_global_features(state, source)

        full_state_vector = source_features + target_features + global_features
        return full_state_vector


    def idx_to_actiontype(self, index: int) -> ActionType:
        action_type_list = [
            ActionType.ScanNetwork,
            ActionType.FindServices,
            ActionType.FindData,
            ActionType.ExploitService,
            ActionType.ExfiltrateData
        ]
        return action_type_list[index]

    def select_action(self, observation: Observation, params=None):
        state = observation.state
        # For Checking
        # print("\n[Current Observation]")
        # print(f"  • Known Networks : {', '.join(map(str, state.known_networks))}")
        # print(f"  • Known Hosts    : {', '.join(map(str, state.known_hosts))}")
        # print(f"  • Controlled     : {', '.join(map(str, state.controlled_hosts))}")
        # print(f"  • Known Services : { {str(k): [s.name for s in v] for k, v in state.known_services.items()} }")
        # print(f"  • Known Data     :")
        # for host_ip, data_items in state.known_data.items():
        #     print(f"     - Host {host_ip}:")
        #     for d in data_items:
        #         print(f"         • ID: {d.id}, Owner: {d.owner}, Type: {d.type}, Size: {d.size}")
        # print(f"  • Blocked Hosts  : { {str(k): [str(b) for b in v] for k, v in state.known_blocks.items()} }\n")

        valid_actions = generate_valid_actions(state)
        # print(f"        - valid_actions: {valid_actions}")
        if not valid_actions:
            return choice(valid_actions), None, None, None

        # Build ActionType→idx mapping via your idx_to_actiontype
        # (we assume there are 5 discrete action types 0..4)
        type2idx = { self.idx_to_actiontype(i): i for i in range(5) }

        batch_vecs = []
        mapping   = []  # (action_obj, its_index)

        for a in valid_actions:
            src = a.parameters.get("source_host")
            if src is None:
                continue
            tgt = a.parameters.get("target_host")  # may be None

            # Build feature‐vector
            if tgt is None:
                src_feats    = self.get_source_features(state, src)
                global_feats = self.get_global_features(state, src)
                pad_len = len(self.get_target_features(state, src, src))
                tgt_feats    = [0.0] * pad_len
                vec = src_feats + tgt_feats + global_feats
            else:
                vec = self.build_state_vector(state, src, tgt, a)

            # print(f"    - feature‐vector: {vec}")
            batch_vecs.append(torch.tensor(vec, dtype=torch.float32))
            mapping.append((a, type2idx[a.action_type]))

        if not batch_vecs:
            return choice(valid_actions), None, None, None

        batch     = torch.stack(batch_vecs).to(device)       # [N,D]
        logits    = self.policy(batch, params=params)       # [N,5]
        probs     = F.softmax(logits, dim=-1)               # [N,5]

        # [1st approach] Score each candidate by its own action‐type probability, select the best action
        # scores = [probs[i, idx].item() for i, (_, idx) in enumerate(mapping)]
        # best  = int(np.argmax(scores))
        # print(f"scores:{scores}")
        # print(f"best score picked: {best}")

        # [2nd approach] Distribution and sampling instead of arg-max
        scores = torch.stack([
            probs[i, idx] 
            for i, (_, idx) in enumerate(mapping)
        ])  # [N]
        # normalize to make a valid distribution
        dist = Categorical(scores / scores.sum())
        best = dist.sample().item()  # sample one of the N candidates
        # print(f"scores: {scores.tolist()}")
        # print(f"Sampled score: {best}")
        
        best_action, best_idx = mapping[best]
        best_vec    = batch_vecs[best]
        best_logits = logits[best]
        # print(f"best action: {best_action}, best_idx: {best_idx}, best_vec: {best_vec}, best_logits: {best_logits}")


        return best_action, best_vec, best_logits, best_idx

    def play_game(self, params=None, keep_layout=False):
        """
        Reset → play one full episode → return the terminal observation + stats.
        """
        if keep_layout: # in single task, network layout (topology and IPs) must remain fixed.
            # This doesn't use use_dynamic_addresses. → work as False 
            observation = self.request_game_reset_keep_layout()
            # print("★★★ [Using Same Network Layout.]")

        else: # new task, new batch, network layout should be changed.
            # use_dynamic_addresses = True
            observation = self.request_game_reset()  
            # print("★★★ [Reset the game]")
        
        last_observation = observation
        total_reward = 0
        training_data = []
        num_steps = 0
        episodic_returns = []

        goal_info = observation.info if observation and observation.info else {}
        goal_ip = goal_info.get("goal_ip", None) or goal_info.get("goal", None)
        goal_desc = goal_info.get("goal_description", "Unknown")
        # print(f"\n🚀 [NEW EPISODE STARTED]") # For Checking
        # print(f"    → Goal: {goal_desc}")
        
        self._logger.info("Playing one episode")
        
        # 2) roll out until terminal
        while observation and not observation.end:
            num_steps += 1
            episodic_returns.append(observation.reward)

            action, state_vec, logits, action_idx = self.select_action(observation, params)

            if action is not None:
                src = action.parameters.get("source_host")
                tgt = action.parameters.get("target_host")
                # For Checking
                # print(f"[Step {num_steps}] Action: {action.action_type.name}, Source: {src}, Target: {tgt}")
                # print(f"         → Reward: {observation.reward}, End: {observation.end}, Info: {observation.info}")
                # if state_vec is not None:
                #     print(f"         → State Vec: {state_vec.tolist()[:5]}...")  # print only 1st few dims
                #     probs = F.softmax(logits, dim=0)
                #     print(f"         → Policy Probs: {probs.tolist()}")

            if state_vec is not None:
                training_data.append((state_vec, logits, action_idx, observation.reward))
            
            observation = self.make_step(action)
            
            if observation is not None:
                last_observation = observation

        # 3) at end, last_observation holds our final valid step
        total_reward = np.sum(episodic_returns)
        self._logger.info(f"Episode ended → return={total_reward}, steps={num_steps}")
        # For Checking
        # print(f"[play_game] Final Observation → end={last_observation.end}, info={last_observation.info}")

        return last_observation, total_reward, num_steps, training_data
    
    def collect_episodes(self, total_episodes: int, params=None, keep_layout=False):
        episodes = []
        training_data_all = []
        all_total_rewards = []
        wins = detected = max_steps = 0
        num_win_steps = num_detected_steps = num_max_steps_steps = []
        num_win_returns = num_detected_returns = num_max_steps_returns = []

        # register once
        self.register()
        # For Checking
        # print(f" [Agent Registered - It'll run {total_episodes} episodes.] ")

        for i in range(total_episodes):
            
            last_obs, total_reward, num_steps, training_data = self.play_game(params, keep_layout=keep_layout)
            # print(f"[Episode {i+1}] Steps: {num_steps:>3}, Total Reward: {total_reward:>5.1f}, End: {last_obs.info.get('end_reason') if last_obs.info else 'N/A'}")
            
            info = last_obs.info
            if info and info.get('end_reason') == AgentStatus.Fail:
                detected += 1
                num_detected_steps.append(num_steps)
                num_detected_returns.append(total_reward)
            elif info and info.get('end_reason') == AgentStatus.Success:
                wins += 1
                num_win_steps.append(num_steps)
                num_win_returns.append(total_reward)
            elif info and info.get('end_reason') == AgentStatus.TimeoutReached:
                max_steps += 1
                num_max_steps_steps.append(num_steps)
                num_max_steps_returns.append(total_reward)
                

            episodes.append(last_obs)
            training_data_all.append(training_data)
            all_total_rewards.append(total_reward)
            # print(" [Environment Reset]")

        self.log_performance(
            episode=total_episodes,
            wins=wins, detected=detected, max_steps=max_steps,
            num_win_steps=num_win_steps, num_detected_steps=num_detected_steps, num_max_steps_steps=num_max_steps_steps,
            num_win_returns=num_win_returns, num_detected_returns=num_detected_returns, num_max_steps_returns=num_max_steps_returns
        )
        win_rate = (wins / total_episodes) * 100
        return episodes, training_data_all, all_total_rewards, win_rate

    def log_performance(self, episode, wins, detected, max_steps,
                    num_win_steps, num_detected_steps, num_max_steps_steps,
                    num_win_returns, num_detected_returns, num_max_steps_returns):

        eval_win_rate = (wins / episode) * 100
        eval_detection_rate = (detected / episode) * 100
        eval_average_returns = np.mean(num_detected_returns + num_win_returns + num_max_steps_returns)
        eval_std_returns = np.std(num_detected_returns + num_win_returns + num_max_steps_returns)
        eval_average_episode_steps = np.mean(num_win_steps + num_detected_steps + num_max_steps_steps)
        eval_std_episode_steps = np.std(num_win_steps + num_detected_steps + num_max_steps_steps)
        eval_average_win_steps = np.mean(num_win_steps) if num_win_steps else 0
        eval_std_win_steps = np.std(num_win_steps) if num_win_steps else 0
        eval_average_detected_steps = np.mean(num_detected_steps) if num_detected_steps else 0
        eval_std_detected_steps = np.std(num_detected_steps) if num_detected_steps else 0
        eval_average_max_steps_steps = np.mean(num_max_steps_steps) if num_max_steps_steps else 0
        eval_std_max_steps_steps = np.std(num_max_steps_steps) if num_max_steps_steps else 0

        text = f'''
        Final evaluation after {episode} episodes:
            Wins={wins}, Detections={detected},
            Win rate={eval_win_rate:.2f}%,
            Detection rate={eval_detection_rate:.2f}%,
            Avg return={eval_average_returns:.2f} ± {eval_std_returns:.2f},
            Avg episode steps={eval_average_episode_steps:.2f} ± {eval_std_episode_steps:.2f},
            Avg win steps={eval_average_win_steps:.2f} ± {eval_std_win_steps:.2f},
            Avg detected steps={eval_average_detected_steps:.2f} ± {eval_std_detected_steps:.2f},
            Avg timeout steps={eval_average_max_steps_steps:.2f} ± {eval_std_max_steps_steps:.2f}
        '''
        # print(text)
        self._logger.info(text)

    def process_training_data(self, training_data_all):
        """
        Flattens episode training data and computes log probabilities.

        Args:
            training_data_all: List of episode lists. Each inner list contains
                            (state_vec, logits, action_idx, reward) tuples.

        Returns:
            log_probs: Tensor of log probabilities for selected actions.
            rewards: Tensor of rewards.
            states: List of state vectors.
        """
        # Extract...
            #   - state_vecs: List of 1D tensors (state vectors) per step
            #   - logits: List of raw logits from policy
            #   - action_idxs: Chosen action indices
            #   - rewards: Reward per step
            #   → Flatten steps from multiple episodes
        flat_steps = [step for ep in training_data_all for step in ep]
        if not flat_steps:
            return torch.tensor([], device=device), torch.tensor([], device=device), []
        
        state_vecs, logits, action_idxs, rewards = zip(*flat_steps)

        # log_probs = []
        # for l, a in zip(logits, action_idxs):
        #     probs = F.softmax(l, dim=0)
        #     log_p = torch.log(probs[a] + 1e-8)  # prevent log(0)
        #     log_probs.append(log_p)

        # log_probs = torch.stack(log_probs)
        log_probs = torch.stack([
            torch.log(F.softmax(l, dim=0)[a] + 1e-8)
            for l, a in zip(logits, action_idxs)
        ])
        rewards = torch.tensor(rewards, dtype=torch.float32)

        return log_probs, rewards, state_vecs

    def compute_returns(self, rewards):
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        return torch.tensor(returns, dtype=torch.float32, device=device)

    def compute_policy_loss_vanilla_RL(self, log_probs, rewards):
        # returns = self.compute_returns(rewards) # how much total future reward.
        # returns = (returns - returns.mean()) / (returns.std() + 1e-8)   # normalizing

        # loss = -torch.sum(torch.stack(log_probs) * returns) # maximizing expected return 
        
        # # print(f"inner loop - inner step {i} loss: {loss}")
        # return loss 

        """
        Accepts log_probs either as a list of scalars or a tensor;
        computes normalized returns and returns the scalar policy loss.
        """
        if log_probs.numel() == 0:
            return torch.tensor(0.0, device=device)

        # build a tensor of log_probs if needed
        if isinstance(log_probs, (list, tuple)):
            logp = torch.stack(log_probs)
        else:
            logp = log_probs
        # compute returns
        returns = self.compute_returns(rewards)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        # policy‐gradient loss
        return -torch.sum(logp * returns)

    def inner_loop(self):
        adapted_params = {name: param.clone().requires_grad_(True) for name, param in self.policy.named_parameters()}

        before_returns = []
        # after_returns = []

        # In this first episode, we should change the network layout by setting keep_layout=False.
        # [For log] Before adaptation
        _, _, total_rewards, win_rate = self.collect_episodes(1, params=adapted_params, keep_layout=False)
        before_returns.append(np.mean(total_rewards))
        
        for i in range(self.inner_steps):
            # Collect episodes with support set using current policy.
            episodes, training_data_all, all_total_rewards, win_rate = self.collect_episodes(self.meta_batch_size, params=adapted_params, keep_layout=True) 
            log_probs, rewards, states = self.process_training_data(training_data_all)

            # vanilla reinforcement loss   
            loss = self.compute_policy_loss_vanilla_RL(log_probs, rewards)  
           
            grads = torch.autograd.grad(loss, adapted_params.values(), create_graph=True, allow_unused=True)
            
            new_adapted = {}
            for (name, param), grad in zip(adapted_params.items(), grads):
                if grad is None:
                    new_adapted[name] = param  # skip update
                else:
                    new_adapted[name] = (param - self.inner_lr * grad).to(device)
            adapted_params = new_adapted
        
            # [For log] After each step -> 7/31 deleted. not using.
            # _, _, total_rewards, win_rate = self.collect_episodes(1, params=adapted_params, keep_layout=True)
            # after_returns.append(np.mean(total_rewards))

        return adapted_params, before_returns

    def outer_loop(self):
        # prepare accumulators 
        N = self.num_meta_batches
        B = self.inner_steps + 1
        acc_before = np.zeros(B, dtype=np.float32)
        acc_after  = 0.0
        all_task_losses = [] 
        after_returns = []

        for i in range(self.num_meta_batches): 

            # Reset to get a new environment for this task
            self._cached_initial_obs = None

            # inner loop adaptation
            # adapted_params, before_returns, after_returns = self.inner_loop()
            adapted_params, before_returns = self.inner_loop()

            self._cached_initial_obs = self._cached_initial_obs  # Still reused
            _, training_data_all, total_rewards, win_rate = self.collect_episodes(self.test_batch_size, params=adapted_params, keep_layout=True)
            
            # accumulate returns across meta-batch
            acc_before += np.array(before_returns)
            acc_after  += np.mean(total_rewards)

            log_probs, rewards, states = self.process_training_data(training_data_all)
            
            loss = self.compute_policy_loss_vanilla_RL(log_probs, rewards)    # 1) vanilla reinforcement
            all_task_losses.append(loss)

        self.optimizer.zero_grad()
        meta_loss = torch.stack(all_task_losses).mean()

        # ---- Regularization Block ----
        lmbda = 1e-4  # regularization weight
        l2_reg = torch.tensor(0., device=device)
        for param in self.policy.parameters():
            l2_reg += torch.norm(param, p=2)  # or p=1 for L1
        meta_loss += lmbda * l2_reg
        # -----------------------------
        meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # now compute *average* before/after returns
        avg_before = acc_before / N      # shape (inner_steps+1,)
        avg_after  = acc_after  / N      # scalar

        return meta_loss.item(), avg_before, avg_after

    def evaluate(self):
        N = self.num_meta_batches
        pre_adapt_rewards = []
        after_win_rates = []
        after_rewards = []

        for i in range(self.num_meta_batches): 
            # print(f"\n[Eval Task {i+1}/{self.num_meta_batches}]")

            # inner loop adaptation
            # adapted_params, before_returns, after_returns = self.inner_loop()
            adapted_params, before_returns = self.inner_loop()
            pre_adapt_rewards.append(np.mean(before_returns))
            
            # Query set evaluation (no further update)
            _, _, total_rewards, win_rate = self.collect_episodes(self.test_batch_size, params=adapted_params)
            
            after_win_rates.append(win_rate)
            after_rewards.append(np.mean(total_rewards))  # average over query episodes

        avg_pre_adapt = np.mean(pre_adapt_rewards)
        avg_eval_win_rate = np.mean(after_win_rates)
        avg_eval_rewards = np.mean(after_rewards)

        # print(f"\n[EVAL SUMMARY] Avg Reward: {avg_eval_rewards:.2f}, Avg Win Rate: {avg_eval_win_rate:.2f}")
        return avg_pre_adapt, avg_eval_win_rate, avg_eval_rewards

def switch_env(agent, host, port):
    agent.host = host
    agent.port = port
    agent.terminate_connection()
    agent.reconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="maml")
    parser.add_argument("--env", default=1, type=int)
    parser.add_argument("--host", default="127.0.0.2")
    parser.add_argument("--port", default=9000, type=int)
    parser.add_argument("--meta_epochs", default=1, type=int)   # 1000
    parser.add_argument("--logdir", default=path.join(path.dirname(path.abspath(__file__)), "logs"))
    parser.add_argument("--mlflow_url", default=None)
    parser.add_argument("--experiment_name", default="NetSecGame_MAML")
    parser.add_argument("--testing", action="store_true")
    args = parser.parse_args()

    makedirs(args.logdir, exist_ok=True)
    logging.basicConfig(filename=path.join(args.logdir, "maml_agent.log"),
                        filemode='w', format='%(asctime)s %(name)s %(levelname)s %(message)s',
                        datefmt='%H:%M:%S', level=logging.INFO)

    if args.agent != "maml":
        raise ValueError("Only MAML agent is supported in this script.")

    # Hyperparameters for MAML
    inner_lr = 0.005
    outer_lr = 0.0001
    inner_steps = 5
    max_steps = 100
    num_meta_batches = 5
    meta_batch_size = 10
    test_batch_size = 10

    # Initialize MAML Agent
    policy = PolicyNetwork(12, (64, 64), 5).to(device)
    agent = MAMLAgent(
        host=args.host,
        port=args.port,
        role="Attacker",
        policy=policy,
        inner_lr=inner_lr,
        outer_lr=outer_lr,
        inner_steps=inner_steps,
        max_steps=max_steps,
        num_meta_batches=num_meta_batches,
        meta_batch_size=meta_batch_size,
        test_batch_size=test_batch_size
    )

    agent.reconnect()
    print(f"[MAML Agent Connected] {args.host}:{args.port}")

    # Set up MLflow
    if args.mlflow_url:
        mlflow.set_tracking_uri(args.mlflow_url)
    mlflow.set_experiment(args.experiment_name)
    
    # for saving result as graph
    meta_losses = []
    before_adapt_returns = []
    after_adapt_returns = []
    eval_before_adapt_returns = []
    eval_after_adapt_returns = []
    eval_win_rates = []

    eval_every = 5   # run full evaluation only every 5 epochs
    eval_epochs = []   # to record which epochs we actually evaluated

    with mlflow.start_run(run_name=args.experiment_name) as run:
        if args.testing:
            print("=== Running Evaluation Only ===")
            win_rate, avg_reward = agent.evaluate()
            mlflow.log_metric("eval_win_rate", win_rate)
            mlflow.log_metric("eval_avg_reward", avg_reward)
        else:
            print(f"=== Starting Meta-Training for {args.meta_epochs} Epochs ===")
            best_win_rate = -float('inf')
            no_improve    = 0
            patience      = 5
            early_stopping = 0
            for epoch in range(1, args.meta_epochs + 1):
                meta_loss, avg_before, avg_after = agent.outer_loop()
                
                meta_losses.append(meta_loss)
                before_adapt_returns.append(avg_before[0])         # Pre-adaptation return
                after_adapt_returns.append(avg_after)          # Post-adaptation return
                
                mlflow.log_metric("meta_loss", meta_loss, step=epoch)
                
                for i, b in enumerate(avg_before):
                    mlflow.log_metric(f"return_before_step_{i}", b, step=epoch)

                # Only one post-adaptation return is available (after all inner steps)
                mlflow.log_metric("return_after_final", avg_after, step=epoch)

                print(f"[Epoch {epoch}] Meta Loss: {meta_loss:.4f}")
                print(f"[Summary Epoch {epoch}] Pre-Adapt Return: {avg_before[0]:.2f}, Post-Adapt Return: {avg_after:.2f}")

                if epoch % eval_every == 0 or epoch == args.meta_epochs:
                    # --- Evaluation after each epoch ---
                    eval_avg_before, win_rate, eval_avg_reward = agent.evaluate()
                    eval_before_adapt_returns.append(eval_avg_before)
                    eval_after_adapt_returns.append(eval_avg_reward)
                    eval_win_rates.append(win_rate) 
                    eval_epochs.append(epoch)

                    mlflow.log_metric("eval_win_rate", win_rate, step=epoch)
                    mlflow.log_metric("eval_avg_reward", eval_avg_reward, step=epoch)
                    print(f"[Eval after Epoch {epoch}] initial avg reward: {eval_avg_before:.2f} Win Rate: {win_rate:.2f}%, Avg Reward: {eval_avg_reward:.2f} \n")
                    
                    if win_rate > best_win_rate:
                        best_win_rate = win_rate
                        no_improve    = 0
                        # save a checkpoint of the policy + optimizer
                        torch.save({
                            'epoch': epoch,
                            'policy_state': agent.policy.state_dict(),
                            'optimizer_state': agent.optimizer.state_dict(),
                            'win_rate': best_win_rate
                        }, path.join(args.logdir, "best_model.pth"))
                    else:
                        no_improve += 1

                    if no_improve >= patience:
                        print(f"⏹️  Early stopping at epoch {epoch} (no improvement in {patience} evals).")
                        early_stopping = epoch
                        break

                if epoch % 50 == 0 or epoch == args.meta_epochs or epoch == early_stopping:
                    # --- 1) Meta-Loss Plot ---
                    plt.figure(figsize=(10, 5))
                    plt.plot(meta_losses, "--", color="black", label="Meta Loss")
                    plt.xlabel("Epoch"); plt.ylabel("Meta-Loss")
                    plt.title("Meta-Learning: Meta-Loss Over Epochs")
                    plt.grid(True); plt.legend(); plt.tight_layout()
                    meta_plot = path.join(args.logdir, f"meta_loss_plot_epoch{epoch}.png")
                    plt.savefig(meta_plot)
                    print(f"[Meta-Loss Plot Saved] → {meta_plot}")

                    # --- 2) Returns Plot ---
                    plt.figure(figsize=(10, 5))
                    plt.plot(before_adapt_returns,  color="blue",  label="Train Pre-Adapt")
                    plt.plot(after_adapt_returns,   color="green", label="Train Post-Adapt")
                    if eval_epochs:
                        plt.plot(eval_epochs, eval_before_adapt_returns, "o:", color="orange", label="Eval Pre-Adapt")
                        plt.plot(eval_epochs, eval_after_adapt_returns,  "o:", color="red",    label="Eval Post-Adapt")
                    plt.xlabel("Epoch"); plt.ylabel("Return")
                    plt.title("Meta-Learning: Returns Over Epochs")
                    plt.grid(True); plt.legend(); plt.tight_layout()
                    returns_plot = path.join(args.logdir, f"returns_plot_epoch{epoch}.png")
                    plt.savefig(returns_plot)
                    print(f"[Returns Plot Saved] → {returns_plot}")

                    # --- 3) Win-Rate Plot ---
                    plt.figure(figsize=(10, 5))
                    if eval_epochs:
                        plt.plot(eval_epochs, eval_win_rates, "x-.", color="purple", label="Eval Win Rate")
                    plt.xlabel("Epoch"); plt.ylabel("Win Rate (%)")
                    plt.title("Meta-Learning: Evaluation Win Rate")
                    plt.grid(True); plt.legend(); plt.tight_layout()
                    winrate_plot = path.join(args.logdir, f"winrate_plot_epoch{epoch}.png")
                    plt.savefig(winrate_plot)
                    print(f"[Win-Rate Plot Saved] → {winrate_plot}")

            print("=== Training Completed ===")
            
            # # --- 1) Meta-Loss Plot ---
            # plt.figure(figsize=(10, 5))
            # plt.plot(meta_losses, label="Meta Loss", color="black", linestyle="--")
            # plt.xlabel("Epoch")
            # plt.ylabel("Meta-Loss")
            # plt.title("Meta-Learning: Meta-Loss Over Epochs")
            # plt.grid(True)
            # plt.legend()
            # plt.tight_layout()
            # meta_plot = path.join(args.logdir, "meta_loss_plot.png")
            # plt.savefig(meta_plot)
            # print(f"[Meta-Loss Plot Saved] → {meta_plot}")


            # # --- 2) Returns Plot ---
            # plt.figure(figsize=(10, 5))
            # plt.plot(before_adapt_returns, label="Train Pre-Adapt",     color="blue")
            # plt.plot(after_adapt_returns,  label="Train Post-Adapt",    color="green")
            # if eval_epochs:
            #     plt.plot(eval_epochs, eval_before_adapt_returns, label="Eval Pre-Adapt",  linestyle=":", color="orange", marker="o")
            #     plt.plot(eval_epochs, eval_after_adapt_returns,  label="Eval Post-Adapt", linestyle=":", color="red",    marker="o")
            # plt.xlabel("Epoch")
            # plt.ylabel("Return")
            # plt.title("Meta-Learning: Returns Over Epochs")
            # plt.grid(True)
            # plt.legend()
            # plt.tight_layout()
            # returns_plot = path.join(args.logdir, "returns_plot.png")
            # plt.savefig(returns_plot)
            # print(f"[Returns Plot Saved] → {returns_plot}")


            # # --- 3) Win-Rate Plot ---
            # plt.figure(figsize=(10, 5))
            # if eval_epochs:
            #     plt.plot(eval_epochs, eval_win_rates, label="Eval Win Rate", linestyle="-.", marker="x", color="purple")
            # plt.xlabel("Epoch")
            # plt.ylabel("Win Rate (%)")
            # plt.title("Meta-Learning: Evaluation Win Rate")
            # plt.grid(True)
            # plt.legend()
            # plt.tight_layout()
            # winrate_plot = path.join(args.logdir, "winrate_plot.png")
            # plt.savefig(winrate_plot)
            # print(f"[Win-Rate Plot Saved] → {winrate_plot}")

        print(f"Run saved at: {mlflow.get_tracking_uri()}, run_id: {run.info.run_id}")
        agent.terminate_connection()
