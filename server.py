import socket
import threading
import pickle
import numpy as np
import phe.paillier as paillier
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
import time

HOST = '127.0.0.1'
PORT = 65432

# FIXED configuration with proper scaling
N_CLIENTS = 3
N_ITER = 10
ETA = 0.1  # Proper learning rate
KEY_LENGTH = 1024
GRADIENT_SCALE = 1000  # Reasonable scaling factor

def deserialize_encrypted_vector(pubkey, data):
    return [paillier.EncryptedNumber(pubkey, c) for c in data]

class ClientHandler(threading.Thread):
    def __init__(self, conn, addr, client_id, server):
        super().__init__()
        self.conn = conn
        self.addr = addr
        self.client_id = client_id
        self.server = server
        self.running = True
        self.conn.settimeout(60)

    def send_message(self, message):
        try:
            msg_bytes = message.encode() if isinstance(message, str) else message
            length = len(msg_bytes).to_bytes(4, 'big')
            self.conn.sendall(length + msg_bytes)
            return True
        except Exception as e:
            print(f"Error sending message to client {self.client_id}: {e}")
            return False

    def receive_message(self):
        try:
            length_bytes = self.conn.recv(4)
            if not length_bytes:
                return None
            length = int.from_bytes(length_bytes, 'big')
            
            data = b''
            while len(data) < length:
                chunk = self.conn.recv(min(8192, length - len(data)))
                if not chunk:
                    return None
                data += chunk
            return data
        except Exception as e:
            print(f"Error receiving message from client {self.client_id}: {e}")
            return None

    def run(self):
        print(f"Client {self.client_id} connected from {self.addr}")
        
        try:
            # Send public key
            pubkey_bytes = pickle.dumps(self.server.pubkey)
            self.send_message(pubkey_bytes)
            
            # Send data parameters (normalization parameters)
            data_params = {
                'X_mean': self.server.X_mean,
                'X_std': self.server.X_std,
                'y_mean': self.server.y_mean,
                'y_std': self.server.y_std,
                'n_features': self.server.n_features
            }
            params_bytes = pickle.dumps(data_params)
            self.send_message(params_bytes)
            
            print(f"Sent normalization parameters to client {self.client_id}")
        except Exception as e:
            print(f"Error sending initial data to client {self.client_id}: {e}")
            self.running = False

        with self.server.client_lock:
            self.server.ready_clients.add(self.client_id)
            self.server.client_condition.notify_all()

    def send_weights(self):
        try:
            weights_bytes = pickle.dumps(self.server.global_weights)
            return self.send_message(weights_bytes)
        except Exception as e:
            print(f"Error sending weights to client {self.client_id}: {e}")
            return False

    def receive_gradient(self):
        try:
            data = self.receive_message()
            if data is None:
                return None
            
            encrypted_grad_serial = pickle.loads(data)
            encrypted_grad = deserialize_encrypted_vector(self.server.pubkey, encrypted_grad_serial)
            return encrypted_grad
        except Exception as e:
            print(f"Error receiving gradient from client {self.client_id}: {e}")
            return None

    def stop_client(self):
        try:
            self.send_message("STOP")
            self.running = False
        except Exception as e:
            print(f"Error stopping client {self.client_id}: {e}")

class FixedFederatedServer:
    def __init__(self):
        print("Generating Paillier keypair...")
        self.pubkey, self.privkey = paillier.generate_paillier_keypair(n_length=KEY_LENGTH)
        self.global_weights = None
        self.clients = {}
        self.ready_clients = set()
        self.client_lock = threading.Lock()
        self.client_condition = threading.Condition(self.client_lock)
        
        # Store normalization parameters to send to clients
        self.X_mean = None
        self.X_std = None
        self.y_mean = None
        self.y_std = None
        self.n_features = None

    def prepare_global_parameters(self):
        """Prepare global normalization parameters with PROPER scaling"""
        print("Computing global normalization parameters...")
        diabetes = load_diabetes()
        X_full = diabetes.data
        y_full = diabetes.target
        
        print(f"Original data ranges:")
        print(f"X: [{X_full.min():.3f}, {X_full.max():.3f}]")
        print(f"y: [{y_full.min():.3f}, {y_full.max():.3f}]")
        
        # FIXED: Use StandardScaler for proper normalization
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        
        X_scaled = scaler_X.fit_transform(X_full)
        y_scaled = scaler_y.fit_transform(y_full.reshape(-1, 1)).flatten()
        
        # Store parameters for client normalization
        self.X_mean = scaler_X.mean_
        self.X_std = scaler_X.scale_
        self.y_mean = scaler_y.mean_[0]
        self.y_std = scaler_y.scale_[0]
        
        # Add intercept term
        X_scaled = np.c_[X_scaled, np.ones(X_scaled.shape[0])]
        self.n_features = X_scaled.shape[1]
        
        print(f"After normalization:")
        print(f"X: [{X_scaled.min():.3f}, {X_scaled.max():.3f}]")
        print(f"y: [{y_scaled.min():.3f}, {y_scaled.max():.3f}]")
        print(f"Features: {self.n_features} (including intercept)")
        
        # FIXED: Initialize weights properly
        self.global_weights = np.zeros(self.n_features) # Start with zero weights
        print(f"Initialized global weights: {self.global_weights}")
        
        # Test numerical stability
        X_test = X_scaled[:10]
        y_test = y_scaled[:10]
        pred_test = X_test.dot(self.global_weights)
        error_test = pred_test - y_test
        grad_test = X_test.T.dot(error_test) / len(X_test)
        print(f"Initial test gradient norm: {np.linalg.norm(grad_test):.6f}")

    def wait_for_clients(self):
        print(f"Waiting for {N_CLIENTS} clients to connect...")
        with self.client_condition:
            while len(self.ready_clients) < N_CLIENTS:
                self.client_condition.wait(timeout=120)
                if len(self.ready_clients) < N_CLIENTS:
                    print(f"Connected clients: {len(self.ready_clients)}/{N_CLIENTS}")
        print("All clients connected and ready!")

    def federated_round(self, iteration):
        """Execute one round with FIXED gradient handling"""
        print(f"\n--- Federated Round {iteration + 1}/{N_ITER} ---")
        
        # Send weights to all clients
        print("Sending weights to clients...")
        active_clients = []
        for client_id, handler in self.clients.items():
            if handler.running and handler.send_weights():
                active_clients.append(client_id)
            else:
                print(f"Client {client_id} is not responsive")

        if not active_clients:
            print("No active clients remaining!")
            return False

        # Collect gradients from active clients
        print(f"Collecting gradients from {len(active_clients)} clients...")
        gradients = {}
        
        for client_id in active_clients:
            handler = self.clients[client_id]
            gradient = handler.receive_gradient()
            if gradient is not None:
                gradients[client_id] = gradient
                print(f"Received gradient from client {client_id}")
            else:
                print(f"Failed to receive gradient from client {client_id}")

        if not gradients:
            print("No gradients received!")
            return False

        # Aggregate encrypted gradients
        print("Aggregating gradients...")
        agg_enc_grad = None
        for grad in gradients.values():
            if agg_enc_grad is None:
                agg_enc_grad = grad[:]
            else:
                for i in range(len(grad)):
                    agg_enc_grad[i] = agg_enc_grad[i] + grad[i]

        # Decrypt and average
        print("Decrypting aggregated gradients...")
        try:
            agg_grad = np.array([self.privkey.decrypt(c) for c in agg_enc_grad]) / len(gradients)
            
            # Unscale gradients
            agg_grad = agg_grad / GRADIENT_SCALE
            
            # Check for numerical issues
            if np.any(np.isnan(agg_grad)) or np.any(np.isinf(agg_grad)):
                print("🚨 ERROR: NaN or Inf in aggregated gradient!")
                return False
            
            # Gradient norm for monitoring
            grad_norm = np.linalg.norm(agg_grad)
            print(f"Gradient norm: {grad_norm:.6f}")
            
            # FIXED: Reasonable gradient clipping
            max_grad_norm = 1.0  # More reasonable threshold
            if grad_norm > max_grad_norm:
                agg_grad = agg_grad * (max_grad_norm / grad_norm)
                print(f"Gradient clipped: {grad_norm:.6f} → {max_grad_norm:.6f}")
            
            # Update global weights
            old_weights = self.global_weights.copy()
            self.global_weights -= ETA * agg_grad
            
            # Monitor weight changes
            weight_change = np.linalg.norm(self.global_weights - old_weights)
            print(f"Weight change norm: {weight_change:.6f}")
            print(f"Weight range: [{self.global_weights.min():.6f}, {self.global_weights.max():.6f}]")
            
            return True
            
        except Exception as e:
            print(f"Error in gradient processing: {e}")
            return False

    def evaluate_model(self):
        """Evaluate the final model on the full dataset"""
        print("\n=== Final Model Evaluation ===")
        diabetes = load_diabetes()
        X_full = diabetes.data
        y_full = diabetes.target
        
        # Apply the same normalization as used during training
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        
        X_norm = scaler_X.fit_transform(X_full)
        y_norm = scaler_y.fit_transform(y_full.reshape(-1, 1)).flatten()
        
        # Add intercept
        X_norm = np.c_[X_norm, np.ones(X_norm.shape[0])]
        
        # Make predictions
        predictions_norm = X_norm.dot(self.global_weights)
        mse_norm = np.mean((predictions_norm - y_norm) ** 2)
        
        # Convert back to original scale
        predictions_orig = scaler_y.inverse_transform(predictions_norm.reshape(-1, 1)).flatten()
        mse_orig = np.mean((predictions_orig - y_full) ** 2)
        
        # Calculate R-squared
        ss_res = np.sum((y_full - predictions_orig) ** 2)
        ss_tot = np.sum((y_full - np.mean(y_full)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        print(f"Final MSE (normalized): {mse_norm:.6f}")
        print(f"Final MSE (original scale): {mse_orig:.2f}")
        print(f"R-squared: {r2:.4f}")
        print(f"Final weights: {self.global_weights}")
        
        # Compare with sklearn baseline
        from sklearn.linear_model import LinearRegression
        lr = LinearRegression()
        lr.fit(X_full, y_full)
        sklearn_pred = lr.predict(X_full)
        sklearn_mse = np.mean((sklearn_pred - y_full) ** 2)
        print(f"Sklearn baseline MSE: {sklearn_mse:.2f}")

    def start(self):
        self.prepare_global_parameters()
        
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind((HOST, PORT))
            server_socket.listen(N_CLIENTS)
            print(f"Server listening on {HOST}:{PORT}")

            # Accept client connections
            for client_id in range(N_CLIENTS):
                conn, addr = server_socket.accept()
                handler = ClientHandler(conn, addr, client_id, self)
                handler.start()
                self.clients[client_id] = handler

            self.wait_for_clients()

            # Run federated learning rounds
            for iteration in range(N_ITER):
                success = self.federated_round(iteration)
                if not success:
                    print("Federated learning failed, stopping...")
                    break
                time.sleep(1)

            # Evaluate final model
            self.evaluate_model()

            # Save final weights and normalization parameters for webapp
            try:
                with open('final_weights.pkl', 'wb') as f:
                    pickle.dump({
                        'weights': self.global_weights,
                        'X_mean': self.X_mean,
                        'X_std': self.X_std,
                        'y_mean': self.y_mean,
                        'y_std': self.y_std
                    }, f)
                print('Final weights and normalization parameters saved to final_weights.pkl')
            except Exception as e:
                print(f'Error saving final weights: {e}')

            # Stop all clients
            print("\nStopping all clients...")
            for client_id, handler in self.clients.items():
                handler.stop_client()
                handler.join(timeout=5)

        print("Federated learning completed!")

if __name__ == '__main__':
    server = FixedFederatedServer()
    server.start()