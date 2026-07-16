import unittest
import os
import sys
import pandas as pd
import numpy as np
import torch
import gymnasium as gym

sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../'))

from preprocessing import generate_dummy_data, clean_data, preprocess_data_train, preprocess_data_inference
from response import CyberAttackEnv, DQNAgent, DQN

class TestPipeline(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.test_dir = os.path.join(os.path.dirname(__file__), 'temp_test_data')
        cls.models_dir = os.path.join(os.path.dirname(__file__), 'temp_test_models')
        
        if not os.path.exists(cls.test_dir):
            os.makedirs(cls.test_dir)
        if not os.path.exists(cls.models_dir):
            os.makedirs(cls.models_dir)
            
        generate_dummy_data(cls.test_dir)
        cls.dummy_path = os.path.join(cls.test_dir, 'dummy.csv')
        
    @classmethod
    def tearDownClass(cls):
        # Cleanup temp directories
        import shutil
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir)
        if os.path.exists(cls.models_dir):
            shutil.rmtree(cls.models_dir)
            
    def test_01_preprocessing_and_persistence(self):
        # Load and clean dummy
        df = pd.read_csv(self.dummy_path)
        df = clean_data(df)
        self.assertEqual(len(df), 100)
        
        # Test preprocess fit split
        X = df.drop('Label', axis=1)
        y = df['Label']
        
        X_proc, y_encoded = preprocess_data_train(X, y, self.models_dir)
        self.assertEqual(X_proc.shape[1], 78)
        self.assertEqual(len(y_encoded), 100)
        
        # Verify persistence of artifacts
        self.assertTrue(os.path.exists(os.path.join(self.models_dir, 'scaler.pkl')))
        self.assertTrue(os.path.exists(os.path.join(self.models_dir, 'label_encoder_target.pkl')))
        self.assertTrue(os.path.exists(os.path.join(self.models_dir, 'feature_cols.pkl')))
        
        # Test inference scaling (transforms without refitting)
        X_inf = preprocess_data_inference(X, self.models_dir)
        self.assertEqual(X_inf.shape, X_proc.shape)
        np.testing.assert_array_almost_equal(X_inf.values, X_proc.values, decimal=5)

    def test_02_cyber_attack_env(self):
        df = pd.read_csv(self.dummy_path)
        df = clean_data(df)
        
        # Simple preprocess
        X = df.drop('Label', axis=1)
        y = df['Label']
        X_proc, y_encoded = preprocess_data_train(X, y, self.models_dir)
        
        # Combine back
        data = X_proc.copy()
        data['Label'] = y_encoded
        
        env = CyberAttackEnv(data)
        
        # Test Reset (should return state, info)
        state, info = env.reset()
        self.assertEqual(len(state), 79) # 78 features + 1 host health
        self.assertEqual(state[-1], 1.0) # initial health is 1.0
        self.assertIsInstance(info, dict)
        
        # Test Step (should return 5 items: obs, reward, terminated, truncated, info)
        # Action 0 = Allow. The first index has label 0 (BENIGN), so action 0 should keep health at 1.0
        obs, reward, terminated, truncated, info = env.step(0)
        self.assertEqual(len(obs), 79)
        self.assertEqual(obs[-1], 1.0)
        self.assertEqual(reward, 1.0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        
    def test_03_dqn_agent_and_networks(self):
        # Validate DQN Net structure
        net = DQN(input_dim=79, output_dim=4)
        dummy_input = torch.randn(5, 79)
        output = net(dummy_input)
        self.assertEqual(output.shape, (5, 4))
        
        # Validate agent functions
        agent = DQNAgent(state_dim=79, action_dim=4, batch_size=4)
        
        # Action selector
        state = np.random.rand(79).astype(np.float32)
        action = agent.act(state)
        self.assertTrue(0 <= action < 4)
        
        # Replay and training step
        agent.remember(state, action, 1.0, state, False)
        agent.remember(state, action, -1.0, state, True)
        agent.remember(state, action, 5.0, state, False)
        agent.remember(state, action, -5.0, state, False)
        
        # Replay training update
        agent.replay()
        self.assertTrue(agent.epsilon < 1.0)

if __name__ == '__main__':
    unittest.main()
