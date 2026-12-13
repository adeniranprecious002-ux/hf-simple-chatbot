# Simple Chatbot with Hugging Face Transformers

Two terminal chatbots running on CPU, built to understand how
chatbots work under the hood.

- `chatbot.py`: Seq2Seq model (facebook/blenderbot-400M-distill) with
  manual prompt building and history management
- `chatbot_llm.py`: causal LLM (HuggingFaceTB/SmolLM2-360M-Instruct)
  using chat templates and system/user/assistant roles

## Setup
python3 -m venv my_env
source my_env/bin/activate
pip install -r requirements.txt

## Run
python chatbot.py
python chatbot_llm.py

## Web interface (web-interface/)
Flask backend serving the chatbot at /chatbot, plus a chat page.
Run: cd web-interface && flask run
Front-end template based on IBM's Skills Network lab (Apache 2.0).

## What I changed / observed
- Added a guard that ignores empty input (it caused the model to hallucinate)
- Raised max_new_tokens so replies don't cut off mid-sentence
- Compared system prompts and temperature settings
- Small models run fast on CPU but drift and lose accuracy

## Credit
Based on the IBM Skills Network guided lab
"Create Simple Chatbot with Open Source LLMs using Python and Hugging Face".