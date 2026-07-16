import numpy as np
import gymnasium as gym
from gymnasium import spaces
import random
import os
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

class CyberAttackEnv(gym.Env):
    """
    Custom Environment representing a simplified host security state.
    Actions affect the host's health, making it a true MDP.
    """
    def __init__(self, data_samples):
        super(CyberAttackEnv, self).__init__()
        
        self.data_samples = data_samples.reset_index(drop=True)
        self.current_step = 0
        self.max_steps = len(data_samples)
        self.host_health = 1.0
        
        # Action space: 0: Allow, 1: Block, 2: Alert, 3: Isolate
        self.action_space = spaces.Discrete(4)
        
        # Observation space: features + host_health
        n_features = data_samples.shape[1] - 1  # Exclude label
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(n_features + 1,), dtype=np.float32
        )
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.host_health = 1.0
        return self._get_obs(), {}
    
    def _get_obs(self):
        obs_packet = self.data_samples.iloc[self.current_step].drop('Label').values
        obs = np.append(obs_packet, self.host_health).astype(np.float32)
        return obs
    
    def step(self, action):
        label = self.data_samples.iloc[self.current_step]['Label']
        is_attack = (label != 0)
        
        reward = 0.0
        terminated = False
        truncated = False
        
        # Host Health Transition and Reward Design
        if action == 0:  # Allow
            if not is_attack:
                reward = 1.0  # Correctly allowed normal traffic
            else:
                reward = -10.0  # Permitted an attack!
                self.host_health = max(0.0, self.host_health - 0.2)
        elif action == 1:  # Block
            if is_attack:
                reward = 5.0  # Blocked attack
            else:
                reward = -5.0  # Blocked normal traffic (False Positive)
        elif action == 2:  # Alert
            if is_attack:
                reward = 2.0  # Flagged attack
            else:
                reward = -1.0  # False alarm
        elif action == 3:  # Isolate
            if is_attack:
                reward = 5.0  # Isolated threat
            else:
                reward = -10.0  # Isolated normal user (Severe business interruption)
            # Isolation shuts down the compromised interfaces and restores health
            self.host_health = 1.0
            
        # Check termination condition
        if self.host_health <= 0.0:
            terminated = True
            
        self.current_step += 1
        if self.current_step >= self.max_steps:
            terminated = True
            
        if terminated:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            obs = self._get_obs()
            
        return obs, reward, terminated, truncated, {}

class ReplayBuffer:
    """
    Standard Experience Replay Buffer to break temporal correlation.
    """
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (
            np.array(state, dtype=np.float32),
            np.array(action, dtype=np.int64),
            np.array(reward, dtype=np.float32),
            np.array(next_state, dtype=np.float32),
            np.array(done, dtype=np.float32)
        )
        
    def __len__(self):
        return len(self.buffer)

class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    """
    DQN Agent with Target Network and Replay Buffer.
    """
    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.01, batch_size=64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.batch_size = batch_size
        
        self.model = DQN(state_dim, action_dim)
        self.target_model = DQN(state_dim, action_dim)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
        self.memory = ReplayBuffer(capacity=10000)
        self.steps_done = 0
        self.update_target_every = 200
        
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_dim)
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_t)
        return torch.argmax(q_values).item()
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)
        
    def replay(self):
        if len(self.memory) < self.batch_size:
            return
            
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions).unsqueeze(1)
        rewards_t = torch.FloatTensor(rewards)
        next_states_t = torch.FloatTensor(next_states)
        dones_t = torch.FloatTensor(dones)
        
        # Predict Q values
        q_values = self.model(states_t).gather(1, actions_t).squeeze(1)
        
        # Calculate target Q values using target network
        with torch.no_grad():
            next_q_values = self.target_model(next_states_t).max(1)[0]
            expected_q_values = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)
            
        loss = self.criterion(q_values, expected_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.steps_done += 1
        if self.steps_done % self.update_target_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())
            
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay

def train_rl_agent(data_samples, episodes=10, batch_size=64):
    env = CyberAttackEnv(data_samples)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = DQNAgent(state_dim, action_dim, batch_size=batch_size)
    
    print(f"Training DQN Agent on {len(data_samples)} samples...")
    for e in range(episodes):
        state, _ = env.reset()
        total_reward = 0.0
        done = False
        
        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.remember(state, action, reward, next_state, done)
            agent.replay()
            
            state = next_state
            total_reward += reward
            
        print(f"Episode {e+1}/{episodes}, Total Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.4f}")
        
    return agent

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from preprocessing import get_train_test_data
    
    data_dir = os.path.join(os.path.dirname(__file__), '../data/raw')
    models_dir = os.path.join(os.path.dirname(__file__), '../models')
    
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    X_train, _, y_train, _ = get_train_test_data(data_dir, models_dir=models_dir)
    
    if X_train is not None:
        train_data = X_train.copy()
        train_data['Label'] = y_train
        # Sample subset for training speed
        sample_data = train_data.sample(n=min(2000, len(train_data)), random_state=42)
        
        agent = train_rl_agent(sample_data, episodes=10)
        
        # Save agent state weights
        torch.save(agent.model.state_dict(), os.path.join(models_dir, 'dqn_model.pth'))
        print("DQN Response Agent weights saved successfully.")
