
 <u>Financial Reasoning Enhanced: SFT + GRPO Fine-Tuning</u>

This project demonstrates an advanced fine-tuning pipeline for financial reasoning tasks using a two-phase approach: Supervised Fine-Tuning (SFT) followed by Group Relative Policy Optimization (GRPO). It transforms the Gemma-3-270m-it model into a specialized financial analyst capable of "Chain-of-Thought" reasoning with verifiable reward structures.

<u>Overview</u>

The Financial Reasoning Enhanced pipeline combines structured supervised learning with reinforcement learning to ensure models don't just predict sentiment, but provide logical justifications.

SFT Phase: Initial training to bake in the "Output Contract" (XML tags) and financial vocabulary.

GRPO Phase: Reinforcement learning that rewards accuracy, keyword relevance, and original thinking while penalizing repetitive "canned" templates.

Teacher Alignment: Uses FinBERT as a reference "Teacher" model to provide ground-truth sentiment rewards during the RL phase.

<u>Key Features</u>

Multi-level Reward System: Combines format compliance, sentiment accuracy, keyword relevance, and output diversity.

FinBERT Integration: Real-time alignment with specialized financial BERT models.

Unsloth Optimized: Utilizes 4-bit quantization for efficient training on consumer-grade GPUs (T4/3060+).

Dynamic Fallback: Automatic synthetic data generation if the HuggingFace Hub is unreachable.

Interactive Gradio Dashboard: Professional UI for real-time inference with "Thinking" visualization.

<u>Setup</u>
Environment Requirements

GPU: Minimum 15GB VRAM (Tesla T4 or better).

OS: Linux or Windows (via WSL2).

Installation
code
Bash
download
content_copy
expand_less
pip install unsloth vllm
pip install --no-deps trl peft accelerate bitsandbytes
pip install datasets financial_phrasebank gradio pandas
<u>Usage</u>
1. Training

Run the full pipeline (SFT + GRPO + Saving):

code
Bash
download
content_copy
expand_less
python sft_+_grpo_fine_tuning.py
2. Inference / Live Demo

Launch the Gradio dashboard to test the model:

code
Bash
download
content_copy
expand_less
# Ensure the "financial_thinking_model" folder exists
python sft_+_grpo_fine_tuning.py --demo_only
<u>Advanced Configuration</u>

All hyperparameters are managed via the ProjectConfig class within the script.

<u>Key Arguments</u>
Model & Training
Argument	Value	Description
base_model	unsloth/gemma-3-270m-it	The base LLM used for fine-tuning.
max_seq_length	1024	Maximum context window for inputs.
SFT Parameters
Argument	Value	Description
sft_epochs	3	Number of iterations for supervised learning.
sft_batch_size	4	Batch size for SFT phase.
GRPO Parameters
Argument	Value	Description
grpo_epochs	4	Number of iterations for RL phase.
num_generations	8	Candidates generated per prompt for comparison.
beta	0.04	KL divergence penalty to prevent model collapse.
Data Control

SFT Split: train[:200]

GRPO Split: train[200:300]

LoRA Configuration

Rank (R): 32

Target Modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

<u>Data Format</u>
SFT Training Data (JSONL)
code
JSON
download
content_copy
expand_less
{
  "messages": [
    {"role": "system", "content": "You are a financial analyst..."},
    {"role": "user", "content": "Company X reports 10% profit growth."},
    {"role": "assistant", "content": "<REASONING>Growth indicates strength...</REASONING><SENTIMENT>positive</SENTIMENT><CONFIDENCE>0.85</CONFIDENCE>"}
  ]
}
GRPO Evaluation Data (JSONL)
code
JSON
download
content_copy
expand_less
{
  "prompt": "<system_instruction>\nUser: Analyze: Market is volatile."
}
<u>Reward Function Components</u>

The model is optimized using four verifiable reward functions:

Format Reward: Checks for valid <REASONING>, <SENTIMENT>, and <CONFIDENCE> tags.

Accuracy Reward: Cross-checks sentiment against FinBERT predictions.

Relevance Reward: Bonus for using news-specific keywords (e.g., dividend, hike, debt) in reasoning.

Diversity Reward: Large penalty for using repetitive, generic SFT templates.

<u>Output Structure</u>

The model strictly adheres to the following XML-style format:

code
Xml
download
content_copy
expand_less
<REASONING>
[Step-by-step financial analysis and logic]
</REASONING>
<SENTIMENT>
[POSITIVE | NEGATIVE | NEUTRAL]
</SENTIMENT>
<CONFIDENCE>
[Decimal between 0 and 1]
</CONFIDENCE>
<u>Example Outputs</u>

Input: "The company successfully slashed its massive debt load by selling off underperforming assets."

Expected Expert Output:

Reasoning: The reduction of debt through asset sales improves the balance sheet and reduces interest liability, signaling long-term stability.

Sentiment: POSITIVE

Confidence: 0.92

<u>Performance Monitoring</u>

Reward Tracking: Monitor reward/format_reward (aim for >1.4) and reward/accuracy_reward.

Completion Length: Healthy financial reasoning should average 30-60 tokens.

Clipped Ratio: Watch for high clipped ratios, which indicate the model is learning the reward boundaries.

<u>Troubleshooting</u>
Common Issues

DatasetNotFoundError: The script automatically falls back to internal synthetic data.

Zero Rewards: If rewards stay at 0, increase sft_epochs to help the model learn the tag format first.

OOM on T4: Reduce num_generations from 8 to 4.

Performance Tips

Temperature: Use 0.1 for production inference to ensure analytical focus.

Inference Speed: Ensure FastLanguageModel.for_inference(model) is active in the Gradio class.

<u>Integration with Other Projects</u>

The output financial_thinking_model is a standard PEFT adapter. It can be integrated into larger financial pipelines using:

code
Python
download
content_copy
expand_less
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "financial_thinking_model")
<u>Citation</u>
code
Text
download
content_copy
expand_less
@misc{financial-reasoning-grpo-2026,
  author = {Pavan Kunchala},
  title = {Financial Reasoning Enhanced: SFT + GRPO Fine-Tuning},
  year = {2026},
  publisher = {GitHub}
}
<u>License</u>

This project is licensed under the MIT License. Underneath, the Gemma-3 model is governed by the Google Gemma Terms of Use.
