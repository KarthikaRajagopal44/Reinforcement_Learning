This is a comprehensive documentation for your financial "Thinking" model pipeline. It covers everything from the theoretical training stages to the practical deployment of the Gradio interface.

 Financial "Thinking" Analyst: SFT + GRPO Fine-Tuning

This project implements a multi-stage fine-tuning pipeline for Gemma 3 270M, transforming it into a specialized financial analyst. The model is trained not just to predict sentiment, but to follow a "Chain of Thought" reasoning process using Supervised Fine-Tuning (SFT) followed by Group Relative Policy Optimization (GRPO).

 Overview

The goal of this project is to create a model that follows a strict Output Contract:

Reasoning: A concise internal monologue analyzing financial metrics.

Sentiment: A categorical label (Positive, Neutral, Negative).

Confidence: A calibrated score representing the model's certainty.

The pipeline uses Unsloth for 2x faster training and FinBERT as a "Teacher" model to provide ground-truth sentiment alignment during the Reinforcement Learning phase.

 Key Features

Gemma 3 Optimized: Tailored for the latest Gemma 3 architecture using 4-bit quantization.

Two-Stage Training:

SFT: Teaches the model the XML-tag format and basic financial language.

GRPO: A Reinforcement Learning stage that rewards accuracy, relevant keyword usage, and original thinking while punishing "canned" responses.

FinBERT Teacher: Uses a specialized financial BERT model to provide automated rewards during GRPO.

Interactive Gradio UI: A professional-grade dashboard to test the model with real-world news.

Memory Efficient: Designed to run on consumer-grade GPUs or Colab Free (Tesla T4) using LoRA adapters.

 Setup
Hardware Requirements

GPU: Minimum 16GB VRAM (Tesla T4, RTX 3060/4060) is recommended.

OS: Linux or Windows with WSL2 (Unsloth requires a Linux environment).

Installation
code
Bash
download
content_copy
expand_less
pip install unsloth vllm
pip install --no-deps trl peft accelerate bitsandbytes
pip install datasets financial_phrasebank gradio pandas
 Custom Training & Configuration
Advanced Configuration

Training is controlled via the ProjectConfig class. You can modify these parameters in the script:

Parameter	Default	Description
max_seq_length	1024	Maximum tokens the model can process.
lora_rank	32	Complexity of the LoRA adapter.
sft_epochs	3	Pass count for Supervised Fine-Tuning.
grpo_epochs	4	Pass count for Reinforcement Learning.
num_generations	8	Number of variations generated per GRPO step.
beta	0.04	KL Penalty (prevents the model from diverging too much).
Data Format

The project uses the takala/financial_phrasebank dataset with a fallback to synthetic data if the HuggingFace Hub is inaccessible.

SFT Training Data (Internal Format)
code
JSON
download
content_copy
expand_less
{
  "system": "You are a financial analyst...",
  "user": "Company reports 20% growth.",
  "assistant": "<REASONING>Growth indicates strength...</REASONING><SENTIMENT>positive</SENTIMENT><CONFIDENCE>0.85</CONFIDENCE>"
}
GRPO Evaluation Data

During GRPO, the model is only given the Prompt and must generate the Tags itself to earn rewards.

 Reward Function Components

The "Intelligence" of the model is driven by four reward functions:

Format Reward: Rewards the model for correctly using XML tags and placing them in the correct order.

Accuracy Reward: Rewards the model if its sentiment label matches the prediction of the FinBERT Teacher.

Relevance Reward: Gives bonus points for using specific financial keywords (e.g., debt, margin, revenue) found in the input news.

Diversity Reward: Punishes the model (-1.0) for using "canned" or repetitive sentences, forcing original reasoning.

 Usage
1. Training the Model

Run the script to execute both SFT and GRPO:

code
Python
download
content_copy
expand_less
python sft_+_grpo_fine_tuning.py
2. Launching the Demo

The script automatically launches a Gradio interface. If you want to run it separately:

code
Python
download
content_copy
expand_less
launch_demo()
3. Inference Logic

The process_analysis function handles the "Thinking" extraction:

Temperature 0.1: Used for "Focused" analysis (High accuracy).

Temperature 0.7: Used for "Creative" analysis (Varied reasoning).

 Performance Monitoring & Output
Expected Output Structure
code
Xml
download
content_copy
expand_less
<REASONING>
The company successfully reduced its debt load which strengthens the balance sheet and reduces interest expenses.
</REASONING>
<SENTIMENT>POSITIVE</SENTIMENT>
<CONFIDENCE>0.89</CONFIDENCE>
Performance Monitoring

During training, monitor the following metrics in the logs:

reward/format_reward: Should climb toward 1.5.

reward/accuracy_reward: Should increase as the model aligns with FinBERT.

reward/diversity_reward: Should move from negative to positive as the model stops using templates.

kl: Should stay between 0.1 and 4.0. If it spikes, the model is "collapsing."

 Troubleshooting
Common Issues

Zero Rewards: Usually means the model hasn't learned the tags yet. Increase sft_epochs.

RuntimeError (Dataset): If HuggingFace scripts are blocked, the FinancialDataEngine will automatically switch to Synthetic Fallback Data.

OOM (Out of Memory): Reduce num_generations from 8 to 4, or reduce max_seq_length.

Performance Tips

Use WSL2 on Windows to avoid bitsandbytes errors.

Ensure FastLanguageModel.for_inference(model) is called before launching the UI to get 2x faster responses.

 Integration & License
Integration with Other Projects

You can load the saved adapter into any HuggingFace compatible pipeline:

code
Python
download
content_copy
expand_less
from peft import PeftModel
# base_model = AutoModelForCausalLM...
# model = PeftModel.from_pretrained(base_model, "financial_thinking_model")
Citation

If you use this project, please credit Unsloth for the backend optimization and the ProsusAI team for the FinBERT teacher model.

License

This project is released under the MIT License. The underlying Gemma 3 model is subject to the Google Gemma Terms of Use.
