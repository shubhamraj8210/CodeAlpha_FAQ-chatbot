import json
import nltk
import string
import tkinter as tk
from tkinter import scrolledtext
from datetime import datetime
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Load FAQs
def load_faqs(file_path='faqs.json'):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['faqs']

# Preprocessing
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Load and process FAQs
faqs = load_faqs()
questions = [preprocess(faq['question']) for faq in faqs]
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(questions)

# Get response
def get_response(user_query):
    processed_query = preprocess(user_query)
    query_vector = vectorizer.transform([processed_query])
    similarities = cosine_similarity(query_vector, faq_vectors)
    best_match_index = similarities.argmax()
    best_score = similarities[0][best_match_index]

    if best_score < 0.2:
        return "🤔 I'm sorry, I don't understand. Could you please rephrase your question?"
    return faqs[best_match_index]['answer']

# Send message function
def send_message(event=None):
    user_msg = entry.get().strip()
    if not user_msg:
        return

    timestamp = datetime.now().strftime("%H:%M")

    # Display user message
    chat_area.config(state='normal')
    chat_area.insert(tk.END, f"\n👤 You ({timestamp}):\n", "user_tag")
    chat_area.insert(tk.END, f"{user_msg}\n", "user_msg")

    # Get and display bot response
    if user_msg.lower() in ['quit', 'exit', 'bye']:
        bot_response = "Thank you for chatting! Have a great day! 👋"
    else:
        bot_response = get_response(user_msg)

    chat_area.insert(tk.END, f"\n🤖 Bot ({timestamp}):\n", "bot_tag")
    chat_area.insert(tk.END, f"{bot_response}\n", "bot_msg")

    chat_area.config(state='disabled')
    chat_area.see(tk.END)
    entry.delete(0, tk.END)

# Clear chat
def clear_chat():
    chat_area.config(state='normal')
    chat_area.delete(1.0, tk.END)
    welcome_message()
    chat_area.config(state='disabled')

# Welcome message
def welcome_message():
    chat_area.config(state='normal')
    chat_area.insert(tk.END, "🤖 Bot:\n", "bot_tag")
    chat_area.insert(tk.END, "Hello! 👋 I'm your FAQ Assistant.\n", "bot_msg")
    chat_area.insert(tk.END, "Ask me anything about our products & services!\n\n", "bot_msg")
    chat_area.config(state='disabled')

# GUI Setup
root = tk.Tk()
root.title("🤖 FAQ Chatbot")
root.geometry("550x650")
root.configure(bg="#1e1e2e")
root.resizable(False, False)

# Header
header = tk.Frame(root, bg="#7c3aed", height=60)
header.pack(fill=tk.X)
tk.Label(header, text="🤖 FAQ Chatbot Assistant", font=("Arial", 16, "bold"),
         bg="#7c3aed", fg="white").pack(pady=15)

# Chat area
chat_frame = tk.Frame(root, bg="#1e1e2e")
chat_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

chat_area = scrolledtext.ScrolledText(chat_frame, wrap=tk.WORD, font=("Arial", 11),
                                       bg="#2d2d44", fg="white", state='disabled',
                                       padx=10, pady=10, borderwidth=0)
chat_area.pack(fill=tk.BOTH, expand=True)

# Tags for styling
chat_area.tag_config("user_tag", foreground="#4ade80", font=("Arial", 10, "bold"))
chat_area.tag_config("user_msg", foreground="white", font=("Arial", 11))
chat_area.tag_config("bot_tag", foreground="#60a5fa", font=("Arial", 10, "bold"))
chat_area.tag_config("bot_msg", foreground="#e5e7eb", font=("Arial", 11))

# Entry frame
entry_frame = tk.Frame(root, bg="#1e1e2e")
entry_frame.pack(padx=10, pady=(0, 10), fill=tk.X)

entry = tk.Entry(entry_frame, font=("Arial", 12), bg="#2d2d44", fg="white",
                 insertbackground="white", borderwidth=0)
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5), ipady=10)
entry.bind("<Return>", send_message)

send_btn = tk.Button(entry_frame, text="Send ➤", command=send_message,
                     bg="#7c3aed", fg="white", font=("Arial", 11, "bold"),
                     borderwidth=0, padx=20, cursor="hand2")
send_btn.pack(side=tk.RIGHT, ipady=8)

# Clear button
clear_btn = tk.Button(root, text="🗑️ Clear Chat", command=clear_chat,
                     bg="#ef4444", fg="white", font=("Arial", 10, "bold"),
                     borderwidth=0, padx=15, pady=5, cursor="hand2")
clear_btn.pack(pady=(0, 10))

# Show welcome message
welcome_message()

root.mainloop()