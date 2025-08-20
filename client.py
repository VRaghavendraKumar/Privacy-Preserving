import socket
import pickle
import numpy as np
import phe.paillier as paillier
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
import sys
import time

HOST = '127.0.0.1'
PORT = 65432
GRADIENT_SCALE = 1000  # Match server scaling

def serialize_encrypted_vector(enc_vec):
    return [c.ciphertext() for c in enc_vec]

class FixedFederatedClient:
    def __init__(self, client_id):
        self.client_id = client_id
        self.pubkey = None
        self.X = None
        self.y = None
        self.weights = None
        self.sock = None
        self.data_params = None

    def load_local_data(self):
        """Load and prepare local data with PROPER normalization"""
        print(f"Client {self.client_id}: Loading local dataset...")
        
        # Load the full diabetes dataset
        diabetes = load_diabetes()
        X_full = diabetes.data
        y_full = diabetes.target
        
        # FIXED: Use StandardScaler with server parameters
        scaler_X = StandardScaler()
        scaler_X.mean_ = self.data_params['X_mean']
        scaler_X.scale_ = self.data_params['X_std']
        
        scaler_y = StandardScaler()
        scaler_y.mean_ = np.array([self.data_params['y_mean']])
        scaler_y.scale_ = np.array([self.data_params['y_std']])
        
        # Apply consistent normalization
        X_norm = scaler_X.transform(X_full)
        y_norm = scaler_y.transform(y_full.reshape(-1, 1)).flatten()
        
        # Add intercept
        X_norm = np.c_[X_norm, np.ones(X_norm.shape[0])]
        
        # Shuffle data consistently (same seed for reproducibility)
        np.random.seed(42)
        perm = np.random.permutation(len(y_norm))
        X_norm = X_norm[perm]
        y_norm = y_norm[perm]
        
        # Split data among clients based on client_id
        n_clients = 3
        step = len(X_norm) // n_clients
        
        start_idx = step * self.client_id
        end_idx = step * (self.client_id + 1) if self.client_id < n_clients - 1 else len(X_norm)
        
        self.X = X_norm[start_idx:end_idx]
        self.y = y_norm[start_idx:end_idx]
        
        print(f"Client {self.client_id}: Loaded {self.X.shape[0]} samples, {self.X.shape[1]} features")
        print(f"Client {self.client_id}: Data ranges - X: [{self.X.min():.3f}, {self.X.max():.3f}], y: [{self.y.min():.3f}, {self.y.max():.3f}]")
        print(f"Client {self.client_id}: Sample indices [{start_idx}:{end_idx}]")

    def connect(self):
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(60)
            self.sock.connect((HOST, PORT))
            print(f"Client {self.client_id}: Connected to server")

            # Receive public key
            pubkey_data = self.receive_message()
            if pubkey_data is None:
                raise Exception("Failed to receive public key")
            self.pubkey = pickle.loads(pubkey_data)
            print(f"Client {self.client_id}: Received public key")

            # Receive data parameters
            params_data = self.receive_message()
            if params_data is None:
                raise Exception("Failed to receive data parameters")
            self.data_params = pickle.loads(params_data)
            print(f"Client {self.client_id}: Received normalization parameters")
            
            # Load local data using the parameters
            self.load_local_data()

            return True
        except Exception as e:
            print(f"Client {self.client_id}: Connection failed: {e}")
            return False

    def send_message(self, data):
        try:
            if isinstance(data, str):
                data = data.encode()
            length = len(data).to_bytes(4, 'big')
            self.sock.sendall(length + data)
            return True
        except Exception as e:
            print(f"Client {self.client_id}: Error sending message: {e}")
            return False

    def receive_message(self):
        try:
            length_bytes = self.sock.recv(4)
            if not length_bytes:
                return None
            length = int.from_bytes(length_bytes, 'big')
            
            data = b''
            while len(data) < length:
                chunk = self.sock.recv(min(8192, length - len(data)))
                if not chunk:
                    return None
                data += chunk
            return data
        except Exception as e:
            print(f"Client {self.client_id}: Error receiving message: {e}")
            return None

    def compute_gradient(self):
        """Compute gradient for linear regression with proper validation"""
        try:
            # Linear regression gradient: X^T * (X*w - y) / n
            predictions = self.X.dot(self.weights)
            errors = predictions - self.y
            gradient = self.X.T.dot(errors) / len(self.X)
            
            # Validate gradient
            grad_norm = np.linalg.norm(gradient)
            print(f"Client {self.client_id}: Computed gradient norm: {grad_norm:.6f}")
            
            if np.any(np.isnan(gradient)) or np.any(np.isinf(gradient)):
                print(f"Client {self.client_id}: ERROR - NaN or Inf in gradient!")
                return None
            
            # More reasonable threshold
            if grad_norm > 10.0:
                print(f"Client {self.client_id}: ⚠️  WARNING - Large gradient norm: {grad_norm:.6f}")
                # Apply gradient clipping at client level too
                gradient = gradient * (10.0 / grad_norm)
                print(f"Client {self.client_id}: Clipped gradient norm to: {np.linalg.norm(gradient):.6f}")
            
            # Compute local loss for monitoring
            local_loss = np.mean(errors ** 2)
            print(f"Client {self.client_id}: Local MSE: {local_loss:.6f}")
            
            return gradient
        except Exception as e:
            print(f"Client {self.client_id}: Error computing gradient: {e}")
            return None

    def encrypt_gradient(self, grad):
        """Encrypt gradient with proper scaling and validation"""
        try:
            # Scale gradient
            scaled_grad = grad * GRADIENT_SCALE
            
            print(f"Client {self.client_id}: Scaled gradient range: [{scaled_grad.min():.3f}, {scaled_grad.max():.3f}]")
            
            encrypted = []
            for i, x in enumerate(scaled_grad):
                try:
                    # Check for reasonable values
                    if abs(x) > 1e6:  # Reasonable threshold for Paillier
                        print(f"Client {self.client_id}: ⚠️  WARNING - Large scaled gradient value: {x}")
                        x = np.clip(x, -1e6, 1e6)
                    
                    # Convert to int for Paillier (which expects integers)
                    x_int = int(round(x))
                    enc_val = self.pubkey.encrypt(x_int)
                    encrypted.append(enc_val)
                except Exception as e:
                    print(f"Client {self.client_id}: Error encrypting gradient element {i}: {e}")
                    return None
            
            print(f"Client {self.client_id}: Successfully encrypted {len(encrypted)} gradient elements")
            return encrypted
        except Exception as e:
            print(f"Client {self.client_id}: Error encrypting gradient: {e}")
            return None

    def run_training(self):
        round_num = 0
        
        while True:
            try:
                # Receive weights from server
                weights_data = self.receive_message()
                if weights_data is None:
                    print(f"Client {self.client_id}: No weights received, stopping")
                    break
                
                # Check if it's a stop signal
                try:
                    if weights_data.decode() == "STOP":
                        print(f"Client {self.client_id}: Received stop signal")
                        break
                except:
                    pass

                # Update weights
                self.weights = pickle.loads(weights_data)
                round_num += 1
                print(f"Client {self.client_id}: Round {round_num} - Received weights, range: [{self.weights.min():.6f}, {self.weights.max():.6f}]")

                # Compute gradient
                gradient = self.compute_gradient()
                if gradient is None:
                    print(f"Client {self.client_id}: Failed to compute gradient")
                    break

                # Encrypt gradient
                enc_gradient = self.encrypt_gradient(gradient)
                if enc_gradient is None:
                    print(f"Client {self.client_id}: Failed to encrypt gradient")
                    break

                # Serialize encrypted gradient
                enc_grad_serial = serialize_encrypted_vector(enc_gradient)
                grad_bytes = pickle.dumps(enc_grad_serial)

                # Send encrypted gradient to server
                if not self.send_message(grad_bytes):
                    print(f"Client {self.client_id}: Failed to send gradient")
                    break

                print(f"Client {self.client_id}: Round {round_num} - Sent encrypted gradient")

            except Exception as e:
                print(f"Client {self.client_id}: Training error: {e}")
                break

    def run(self):
        if not self.connect():
            return

        try:
            self.run_training()
        except Exception as e:
            print(f"Client {self.client_id}: Runtime error: {e}")
        finally:
            if self.sock:
                self.sock.close()
            print(f"Client {self.client_id}: Disconnected")

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python client.py <client_id>")
        sys.exit(1)
    
    client_id = int(sys.argv[1])
    if client_id < 0 or client_id >= 3:
        print("Client ID must be 0, 1, or 2")
        sys.exit(1)
    
    client = FixedFederatedClient(client_id)
    client.run()