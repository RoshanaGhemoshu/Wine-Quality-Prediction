import tkinter as tk
from tkinter import messagebox, ttk
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ------------------------------
# Step 1: Load and prepare dataset
# ------------------------------
data = pd.read_csv("WineQT.csv")
X = data.drop("quality", axis=1)
y = data["quality"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

# ------------------------------
# Step 2: Create Enhanced Tkinter UI
# ------------------------------
root = tk.Tk()
root.title("Wine Quality Prediction System")
root.geometry("800x700")
root.resizable(False, False)
root.configure(bg="#f5f5f5")

# Header Frame
header_frame = tk.Frame(root, bg="#6b1f3d", height=120)
header_frame.pack(fill="x")
header_frame.pack_propagate(False)

title = tk.Label(header_frame, text="🍷 Wine Quality Predictor",
                 font=("Helvetica", 28, "bold"), fg="white", bg="#6b1f3d")
title.pack(pady=15)

subtitle = tk.Label(header_frame, text=f"AI-Powered Quality Assessment | Model Accuracy: {accuracy*100:.2f}%",
                    font=("Helvetica", 11), fg="#ffd700", bg="#6b1f3d")
subtitle.pack()

# Main Content Frame
main_frame = tk.Frame(root, bg="#f5f5f5")
main_frame.pack(fill="both", expand=True, padx=30, pady=20)

# Instructions
instruction = tk.Label(main_frame, 
                       text="Enter the wine's chemical properties below to predict its quality rating (0-10)",
                       font=("Helvetica", 10), fg="#555", bg="#f5f5f5", wraplength=700)
instruction.pack(pady=(0, 15))

# Scrollable Frame for Entries
canvas = tk.Canvas(main_frame, bg="#f5f5f5", highlightthickness=0, height=350)
scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
scrollable_frame = tk.Frame(canvas, bg="#f5f5f5")

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# Entry fields with improved styling
entries = {}
entry_frame = tk.Frame(scrollable_frame, bg="#f5f5f5")
entry_frame.pack(fill="both", expand=True, padx=10)

# Create two columns of inputs
cols = list(X.columns)
mid = len(cols) // 2 + len(cols) % 2

for idx, col in enumerate(cols):
    row = idx % mid
    column = idx // mid
    
    # Container for each input
    input_container = tk.Frame(entry_frame, bg="white", relief="solid", borderwidth=1)
    input_container.grid(row=row, column=column, padx=10, pady=8, sticky="ew")
    
    # Label
    label = tk.Label(input_container, text=f"{col.replace('_', ' ').title()}:", 
                     font=("Helvetica", 9, "bold"), fg="#333", bg="white", anchor="w")
    label.pack(side="left", padx=10, pady=8)
    
    # Entry
    entry = tk.Entry(input_container, width=12, font=("Helvetica", 10), 
                     relief="flat", bg="#fafafa", fg="#333")
    entry.pack(side="right", padx=10, pady=5)
    entries[col] = entry

# Configure grid weights for responsive layout
entry_frame.grid_columnconfigure(0, weight=1)
entry_frame.grid_columnconfigure(1, weight=1)

# ------------------------------
# Step 3: Prediction Function
# ------------------------------
def predict_quality():
    try:
        user_input = []
        for col in X.columns:
            val = float(entries[col].get())
            user_input.append(val)
        input_scaled = scaler.transform([user_input])
        prediction = model.predict(input_scaled)
        quality = int(prediction[0])
        
        # Custom result dialog
        result_window = tk.Toplevel(root)
        result_window.title("Prediction Result")
        result_window.geometry("350x200")
        result_window.configure(bg="white")
        result_window.resizable(False, False)
        result_window.grab_set()
        
        # Center the window
        result_window.update_idletasks()
        x = (result_window.winfo_screenwidth() // 2) - (350 // 2)
        y = (result_window.winfo_screenheight() // 2) - (200 // 2)
        result_window.geometry(f"350x200+{x}+{y}")
        
        tk.Label(result_window, text="Prediction Complete!", 
                 font=("Helvetica", 16, "bold"), fg="#6b1f3d", bg="white").pack(pady=20)
        
        tk.Label(result_window, text="Predicted Wine Quality:", 
                 font=("Helvetica", 11), fg="#555", bg="white").pack()
        
        tk.Label(result_window, text=f"{quality}/10", 
                 font=("Helvetica", 32, "bold"), fg="#6b1f3d", bg="white").pack(pady=10)
        
        tk.Button(result_window, text="Close", command=result_window.destroy,
                 bg="#6b1f3d", fg="white", font=("Helvetica", 10, "bold"),
                 relief="flat", padx=30, pady=8, cursor="hand2").pack(pady=10)
        
    except ValueError:
        messagebox.showerror("Invalid Input", 
                           "Please enter valid numeric values for all fields.")

def clear_fields():
    for entry in entries.values():
        entry.delete(0, tk.END)

def fill_sample():
    # Fill with sample values (average values from dataset)
    sample_values = X.mean().to_dict()
    for col, entry in entries.items():
        entry.delete(0, tk.END)
        entry.insert(0, f"{sample_values[col]:.2f}")

# ------------------------------
# Step 4: Bottom Button Frame
# ------------------------------
button_frame = tk.Frame(root, bg="#f5f5f5")
button_frame.pack(pady=20)

predict_btn = tk.Button(button_frame, text="🔮 Predict Quality",
                        command=predict_quality,
                        bg="#6b1f3d", fg="white",
                        font=("Helvetica", 12, "bold"),
                        relief="flat", padx=30, pady=12,
                        cursor="hand2", activebackground="#8b2f4d")
predict_btn.pack(side="left", padx=10)

clear_btn = tk.Button(button_frame, text="🔄 Clear All",
                      command=clear_fields,
                      bg="#555", fg="white",
                      font=("Helvetica", 12, "bold"),
                      relief="flat", padx=30, pady=12,
                      cursor="hand2", activebackground="#666")
clear_btn.pack(side="left", padx=10)

sample_btn = tk.Button(button_frame, text="📋 Fill Sample Data",
                       command=fill_sample,
                       bg="#2c7da0", fg="white",
                       font=("Helvetica", 12, "bold"),
                       relief="flat", padx=30, pady=12,
                       cursor="hand2", activebackground="#3a8fb7")
sample_btn.pack(side="left", padx=10)

# Footer
footer = tk.Label(root, text="Powered by Random Forest ML Algorithm | © 2024",
                  font=("Helvetica", 8), fg="#999", bg="#f5f5f5")
footer.pack(side="bottom", pady=10)

# Bind Enter key to predict
root.bind('<Return>', lambda e: predict_quality())

root.mainloop()