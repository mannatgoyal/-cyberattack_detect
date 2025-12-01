import numpy as np
import gymnasium as gym
from gymnasium import spaces
import random
import pickle
import os

class CyberAttackEnv(gym.Env):
    """
    Custom Environment that follows gym interface.
    """
    def __init__(self, data_samples):
        super(CyberAttackEnv, self).__init__()
        
        self.data_samples = data_samples
        self.current_step = 0
        self.max_steps = len(data_samples)
        
        # Action space: 0: Allow, 1: Block, 2: Alert, 3: Isolate
        self.action_space = spaces.Discrete(4)
        
        # Observation space: The features of the network traffic
        # Assuming normalized features between 0 and 1
        n_features = data_samples.shape[1] - 1 # Exclude label
        self.observation_space = spaces.Box(low=0, high=1, shape=(n_features,), dtype=np.float32)
        
    def reset(self):
        self.current_step = 0
        return self._next_observation()
    
    def _next_observation(self):
        obs = self.data_samples.iloc[self.current_step].drop('Label').values
        return obs
    
    def step(self, action):
        # Get ground truth
        label = self.data_samples.iloc[self.current_step]['Label']
        # 0 is Benign, 1 is Attack (simplified for now)
        is_attack = (label != 0) 
        
        reward = 0
        done = False
        
        # Reward structure
        if action == 0: # Allow
            if not is_attack:
                reward = 1 # Correctly allowed normal traffic
            else:
                reward = -10 # Allowed an attack!
        elif action == 1: # Block
            if is_attack:
                reward = 5 # Correctly blocked attack
            else:
                reward = -5 # Blocked normal traffic (False Positive)
        elif action == 2: # Alert
            if is_attack:
                reward = 2 # Alerted on attack
            else:
                reward = -1 # False alarm
        elif action == 3: # Isolate
            if is_attack:
                reward = 5 # Isolated attack
            else:
                reward = -10 # Isolated normal machine (High disruption)
                
        self.current_step += 1
        if self.current_step >= self.max_steps:
            done = True
            obs = np.zeros(self.observation_space.shape) # Dummy obs
        else:
            obs = self._next_observation()
            
        return obs, reward, done, {}

class QLearningAgent:
    def __init__(self, action_space_size, learning_rate=0.1, discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.01):
        self.q_table = {} # Using dictionary for state-action pairs since state is continuous (will discretize or use approx)
        # For simplicity with continuous state, we might need a different approach or simple discretization.
        # Given the complexity, let's use a simplified state representation or a Deep Q Network.
        # But for this "simple" start, let's try a very basic approximation or just random for now if state is too complex.
        # Actually, let's switch to a simple Table-based Q-learning by hashing the state or using a Neural Network (DQN).
        # To keep it simple and dependency-light, let's use a simple heuristic or a very basic linear approximation.
        
        # Let's use a dictionary but we need to discretize the state.
        # Since features are many, exact Q-table is impossible.
        # Let's implement a simple DQN using PyTorch as it's in requirements.
        pass

import torch
import torch.nn as nn
import torch.optim as optim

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
    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.01):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        
        self.model = DQN(state_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_dim)
        state = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.model(state)
        return torch.argmax(q_values).item()
    
    def train(self, state, action, reward, next_state, done):
        state = torch.FloatTensor(state).unsqueeze(0)
        next_state = torch.FloatTensor(next_state).unsqueeze(0)
        action = torch.LongTensor([action])
        reward = torch.FloatTensor([reward])
        done = torch.FloatTensor([done])
        
        q_values = self.model(state)
        next_q_values = self.model(next_state)
        
        q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)
        next_q_value = next_q_values.max(1)[0]
        expected_q_value = reward + self.gamma * next_q_value * (1 - done)
        
        loss = self.criterion(q_value, expected_q_value.detach())
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.epsilon_decay

def train_rl_agent(data_samples, episodes=10):
    env = CyberAttackEnv(data_samples)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = DQNAgent(state_dim, action_dim)
    
    print("Training RL Agent...")
    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.train(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
        print(f"Episode {e+1}/{episodes}, Total Reward: {total_reward}, Epsilon: {agent.epsilon:.4f}")
        
    return agent

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from preprocessing import get_train_test_data
    
    data_dir = os.path.join(os.path.dirname(__file__), '../data/raw')
    models_dir = os.path.join(os.path.dirname(__file__), '../models')
    
    # Use a small subset for RL training to be fast
    X_train, _, y_train, _ = get_train_test_data(data_dir)
    
    if X_train is not None:
        # Combine for environment
        train_data = X_train.copy()
        train_data['Label'] = y_train
        # Take a small sample
        sample_data = train_data.sample(n=min(1000, len(train_data)), random_state=42)
        
        agent = train_rl_agent(sample_data, episodes=5)
        
        # Save agent
        torch.save(agent.model.state_dict(), os.path.join(models_dir, 'dqn_model.pth'))
        print("RL Agent saved.")
