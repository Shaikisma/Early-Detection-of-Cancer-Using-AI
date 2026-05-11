import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
from AdaptiveMomentEstimation import train_adam_model, predict_adam
from SGDTraining import train_sgd_model, predict_sgd
from MiniBatch import train_minibatch_model, predict_minibatch

class CancerDetectionApp:
    def __init__(self, root):
        self.root = root
        root.title("Early Detection of Cancer using AI")
        root.geometry("800x600")
        root.config(bg='lightyellow')

        self.dataset_path = ""

        # Store accuracies for chart
        self.accuracies = {'adam': None, 'sgd': None, 'minibatch': None}

        self.selected_algo = tk.StringVar(value="adam")

        tk.Label(root, text="Early Detection of Cancer using AI", font=("Helvetica", 20, 'bold'), bg='lightyellow').pack(pady=10)

        tk.Button(root, text="Upload Dataset Folder", font=("Arial", 12), command=self.upload_dataset).pack(pady=8)

        algo_frame = tk.Frame(root, bg='lightyellow')
        algo_frame.pack(pady=10, anchor='w', padx=50)

        tk.Label(algo_frame, text="Choose Training Algorithm:", font=("Arial", 14, 'bold'), bg='lightyellow').pack(anchor='w')

        tk.Radiobutton(algo_frame, text="Adaptive Moment Estimation (Adam)", variable=self.selected_algo, value="adam", font=("Arial", 12), bg='lightyellow').pack(anchor='w')
        tk.Radiobutton(algo_frame, text="Stochastic Gradient Descent (SGD)", variable=self.selected_algo, value="sgd", font=("Arial", 12), bg='lightyellow').pack(anchor='w')
        tk.Radiobutton(algo_frame, text="MiniBatch Gradient Descent", variable=self.selected_algo, value="minibatch", font=("Arial", 12), bg='lightyellow').pack(anchor='w')

        btn_frame = tk.Frame(root, bg='lightyellow')
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Train Model", font=("Arial", 14), width=15, command=self.train_model).grid(row=0, column=0, padx=10)
        tk.Button(btn_frame, text="Predict Image", font=("Arial", 14), width=15, command=self.predict_image).grid(row=0, column=1, padx=10)
        tk.Button(btn_frame, text="View Accuracy", font=("Arial", 14), width=15, command=self.view_accuracy).grid(row=0, column=2, padx=10)

        result_frame = tk.Frame(root)
        result_frame.pack(pady=20, fill='both', expand=True, padx=20)

        self.result_text = tk.Text(result_frame, wrap='word', font=("Consolas", 12))
        self.result_text.pack(side='left', fill='both', expand=True)

        scroll = tk.Scrollbar(result_frame, command=self.result_text.yview)
        scroll.pack(side='right', fill='y')
        self.result_text.config(yscrollcommand=scroll.set)

    def upload_dataset(self):
        path = filedialog.askdirectory()
        if path:
            self.dataset_path = path
            self.result_text.insert(tk.END, f"Dataset folder uploaded: {path}\n\n")

    def train_model(self):
        if not self.dataset_path:
            self.result_text.insert(tk.END, "Error: Please upload dataset folder before training.\n\n")
            return
        algo = self.selected_algo.get()
        self.result_text.insert(tk.END, f"Training started using {algo.upper()} optimizer...\n")
        self.result_text.see(tk.END)
        self.root.update()

        if algo == "adam":
            acc_result = train_adam_model(self.dataset_path, self.result_text)
            self.accuracies['adam'] = float(acc_result.split(":")[-1].strip())
        elif algo == "sgd":
            acc_result = train_sgd_model(self.dataset_path, self.result_text)
            self.accuracies['sgd'] = float(acc_result.split(":")[-1].strip())
        elif algo == "minibatch":
            acc_result = train_minibatch_model(self.dataset_path, self.result_text)
            self.accuracies['minibatch'] = float(acc_result.split(":")[-1].strip())
        else:
            self.result_text.insert(tk.END, "Invalid selection.\n")
            return
        self.result_text.insert(tk.END, acc_result + "\nTraining completed.\n\n")
        self.result_text.see(tk.END)

    def predict_image(self):
        if not self.dataset_path:
            self.result_text.insert(tk.END, "Error: Please upload dataset and train model first.\n\n")
            return
        img_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png")])
        if not img_path:
            return
        algo = self.selected_algo.get()
        self.result_text.insert(tk.END, f"Predicting image using {algo.upper()} optimizer...\n")
        self.result_text.see(tk.END)
        self.root.update()

        try:
            if algo == "adam":
                label = predict_adam(img_path)
            elif algo == "sgd":
                label = predict_sgd(img_path)
            elif algo == "minibatch":
                label = predict_minibatch(img_path)
            else:
                self.result_text.insert(tk.END, "Invalid selection.\n")
                return
            self.result_text.insert(tk.END, f"Prediction Result: {label}\n\n")
            self.result_text.see(tk.END)
        except Exception as e:
            self.result_text.insert(tk.END, f"Prediction failed: {e}\n\n")
            self.result_text.see(tk.END)

    def view_accuracy(self):
        accs = self.accuracies
        if not any(accs.values()):
            self.result_text.insert(tk.END, "No accuracies available. Please train models to see accuracy.\n\n")
            self.result_text.see(tk.END)
            return
        labels = ["Adam", "SGD", "MiniBatch"]
        scores = [accs['adam'] or 0, accs['sgd'] or 0, accs['minibatch'] or 0]
        plt.figure(figsize=(8,6))
        bars = plt.bar(labels, scores, color=['blue', 'green', 'orange'])
        plt.ylim([0,1])
        plt.title("Model Accuracy Comparison")
        plt.ylabel("Accuracy")
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, height * 0.95, f"{score:.4f}", ha='center', color='white', fontsize=11)
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = CancerDetectionApp(root)
    root.mainloop()
