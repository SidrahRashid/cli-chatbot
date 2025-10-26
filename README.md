🧠 Simple CLI Chatbot using Hugging Face Transformers

A lightweight command-line chatbot built using the Hugging Face Transformers library.
This chatbot uses a text-generation model (like Llama 3, Mistral, or GPT-2) to generate responses directly in your terminal.

🚀 Features

✅ Simple command-line interface (CLI)
✅ Uses Hugging Face Transformer models
✅ No external web framework needed
✅ Modular design with 3 Python files
✅ Easy to customize and extend

📁 Project Structure
chatbot-cli/
│
├── main.py          # Entry point – runs the chatbot
├── model_loader.py  # Loads the Hugging Face model and tokenizer
└── chat_memory.py   # Handles and stores chat history

⚙️ Installation
1️⃣ Clone the repository
git clone https://github.com/yourusername/chatbot-cli.git
cd chatbot-cli

2️⃣ Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # For Mac/Linux
venv\Scripts\activate      # For Windows

3️⃣ Install dependencies
pip install transformers torch accelerate

🔑 (Optional) Log in to Hugging Face

If you’re using a gated model like meta-llama/Meta-Llama-3-8B-Instruct, you need to authenticate first.

huggingface-cli login


Paste your token from: https://huggingface.co/settings/tokens

💻 Usage
Run the chatbot
python main.py


Then simply type your messages and press Enter to chat.

Example:

You: Hello!
Bot: Hi there! How can I help you today?


To exit:

You: exit

