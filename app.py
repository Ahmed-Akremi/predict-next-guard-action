import numpy as np, json, os, random, pickle
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier


class GuardActionDataset:
    
    def __init__(self):
        self.actions = ["Walk", "Check Cell", "Rest", "Talk"]
        self.sequences = []
        self.labels = []
    
    def generate_sequences(self, num_sequences=500, sequence_length=5):
        patterns = {
            "Walk": ["Check Cell", "Walk", "Talk"],
            "Check Cell": ["Walk", "Rest", "Talk"],
            "Rest": ["Walk", "Talk", "Rest"],
            "Talk": ["Walk", "Check Cell", "Rest"]
        }
        
        for _ in range(num_sequences):
            sequence = []
            current_action = random.choice(self.actions)
            sequence.append(current_action)
            
            for _ in range(sequence_length - 1):
                next_action = random.choices(patterns[current_action], weights=[0.4, 0.3, 0.3], k=1)[0]
                sequence.append(next_action)
                current_action = next_action
            
            self.sequences.append(sequence[:-1])
            self.labels.append(sequence[-1])
    
    def save_dataset(self, filename="guard_actions_dataset.json"):
        data = {"actions": self.actions, "sequences": self.sequences, "labels": self.labels}
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Dataset saved ({len(self.sequences)} sequences)")
    
    def load_dataset(self, filename="guard_actions_dataset.json"):
        with open(filename) as f:
            data = json.load(f)
        self.actions = data["actions"]
        self.sequences = data["sequences"]
        self.labels = data["labels"]


class GuardActionPredictor:
    
    def __init__(self, actions=None):
        self.actions = actions or ["Walk", "Check Cell", "Rest", "Talk"]
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.actions)
        self.model = None
    
    def prepare_data(self, sequences, labels):
        encoded_sequences = []
        for seq in sequences:
            encoded_seq = [self.label_encoder.transform([action])[0] for action in seq]
            encoded_sequences.append(encoded_seq)
        
        X = np.array(encoded_sequences)
        y = np.array([self.label_encoder.transform([label])[0] for label in labels])
        
        return X, y
    
    def build_model(self):
        self.model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    
    def train(self, X, y, epochs=1, batch_size=16, validation_split=0.2):
        self.model.fit(X, y)
        score = self.model.score(X, y)
        print(f"Training complete! Accuracy: {score:.2%}")
    
    def predict_next_action(self, sequence):
        sequence = [self.label_encoder.transform([action])[0] for action in sequence]
        X = np.array([sequence])
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        predicted_action = self.label_encoder.inverse_transform([prediction])[0]
        confidence = float(np.max(probabilities))
        
        return predicted_action, confidence
    
    def save_model(self, model_path="guard_model.pkl"):
        if self.model:
            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
            with open("label_encoder.pkl", 'wb') as f:
                pickle.dump(self.label_encoder, f)
            print(f"Model saved")
    
    def load_model(self, model_path="guard_model.pkl"):
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            with open("label_encoder.pkl", 'rb') as f:
                self.label_encoder = pickle.load(f)
        else:
            print(f"Model not found: {model_path}")


class GuardActionApp:
    
    def __init__(self):
        self.predictor = GuardActionPredictor()
        self.input_history = []
    
    def load_or_train_model(self):
        if os.path.exists("guard_model.pkl") and os.path.exists("label_encoder.pkl"):
            print("Loading model...")
            self.predictor.load_model()
        else:
            print("Generating dataset...")
            dataset = GuardActionDataset()
            dataset.generate_sequences(num_sequences=500, sequence_length=5)
            dataset.save_dataset()
            
            print("Building model...")
            self.predictor.build_model()
            
            print("Preparing data...")
            X, y = self.predictor.prepare_data(dataset.sequences, dataset.labels)
            
            print("Training model...")
            self.predictor.train(X, y)
            
            print("Saving model...")
            self.predictor.save_model()
    
    def predict(self, sequence):
        if not isinstance(sequence, list) or len(sequence) == 0:
            return None, "Invalid input"
        
        valid_actions = self.predictor.actions
        if not all(action in valid_actions for action in sequence):
            return None, f"Invalid action. Valid: {', '.join(valid_actions)}"
        
        try:
            prediction, confidence = self.predictor.predict_next_action(sequence)
            self.input_history.append({
                "timestamp": datetime.now().isoformat(),
                "input": sequence,
                "output": prediction,
                "confidence": confidence
            })
            return prediction, confidence
        except Exception as e:
            return None, str(e)
    
    def show_menu(self):
        print("\n" + "="*60)
        print("Guard Action Prediction System")
        print("="*60)
        print("Valid actions: Walk | Check Cell | Rest | Talk")
        print("="*60)
        print("1. Predict next action")
        print("2. View history (last 10)")
        print("3. Save history")
        print("4. Run examples")
        print("5. Exit")
        print("="*60)
    
    def run_examples(self):
        examples = [
            ["Walk", "Check Cell", "Walk", "Rest"],
            ["Talk", "Walk", "Check Cell", "Walk"],
            ["Rest", "Talk", "Walk", "Check Cell"],
            ["Walk", "Walk", "Walk", "Walk"],
            ["Check Cell", "Rest", "Check Cell", "Walk"],
            ["Walk", "Check Cell", "Walk", "Rest", "Walk"]
        ]
        
        print("\n" + "="*60)
        print("EXAMPLE PREDICTIONS")
        print("="*60)
        
        for i, seq in enumerate(examples, 1):
            pred, conf = self.predict(seq)
            print(f"\n{i}. Input:  {seq}")
            if pred is None:
                print(f"   Output: {conf}")
            else:
                print(f"   Output: {pred} ({conf:.2%} confidence)")
    
    def view_history(self):
        if not self.input_history:
            print("\nNo predictions yet.")
            return
        
        print("\n" + "="*60)
        print("PREDICTION HISTORY (Last 10)")
        print("="*60)
        for i, record in enumerate(self.input_history[-10:], 1):
            print(f"\n{i}. Input:      {record['input']}")
            print(f"   Output:     {record['output']}")
            print(f"   Confidence: {record['confidence']:.2%}")
    
    def save_history(self):
        if self.input_history:
            with open("prediction_history.json", 'w') as f:
                json.dump(self.input_history, f, indent=2)
            print(f"\nHistory saved ({len(self.input_history)} predictions)")
        else:
            print("\nNo history to save")
    
    def interactive_mode(self):
        while True:
            self.show_menu()
            choice = input("Enter choice (1-5): ").strip()
            
            if choice == '1':
                try:
                    user_input = input("\nSequence (comma-separated): ")
                    sequence = [action.strip() for action in user_input.split(',')]
                    prediction, confidence = self.predict(sequence)
                    
                    if prediction:
                        print(f"\nPredicted: {prediction} ({confidence:.2%} confidence)")
                    else:
                        print(f"\nError: {confidence}")
                except Exception as e:
                    print(f"\nError: {e}")
            
            elif choice == '2':
                self.view_history()
            elif choice == '3':
                self.save_history()
            elif choice == '4':
                self.run_examples()
            elif choice == '5':
                print("\nGoodbye!")
                break
            else:
                print("\nInvalid choice")


def main():
    print("\n" + "="*60)
    print("INITIALIZING GUARD ACTION PREDICTION SYSTEM")
    print("="*60 + "\n")
    
    app = GuardActionApp()
    app.load_or_train_model()
    app.interactive_mode()


if __name__ == "__main__":
    main()
