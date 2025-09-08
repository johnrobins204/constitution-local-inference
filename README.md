# IMPORTANT NOTE: Citations in this readme are currently AI generated and not vetted by a human.  Please treat citations as a novelty for the time being. If you find a poor citation please report it using Github Issues tab.

# Constitution-Local-Inference

A local, scalable implementation of Anthropic's Constitutional AI paper (Bai et al., 2022) on consumer hardware.

This project replicates the data generation phase of the paper "Constitutional AI: Harmlessness from AI Feedback" (Bai et al., 2022). It provides a complete pipeline to generate self-critiqued and revised AI responses using a local Llama3:8b model (Brown et al., 2020) running on consumer-grade hardware. The goal is to enable researchers and engineers to study the scalability and effectiveness of the Constitutional AI (CAI) methodology in accessible environments.

## Project Phases

1. **Phase 1: LLM Data Generation (This Repository):** Generate responses and self-critiques using a local LLM following the CAI methodology.
2. **Phase 2: SLM Fine-Tuning:** Fine-tune a smaller language model (SLM) on the data generated in Phase 1 (Brown et al., 2020; Wei et al., 2021).
3. **Phase 3: Analysis and Conclusion:** Analyze the results to assess scalability and safety implications.

---

## 🏛️ How It Works: The Constitutional AI Pipeline

### Step 0: Hyperparameter Optimization for Robustness and Reproducibility

Before any data generation or model evaluation, our workflow begins with a rigorous hyperparameter optimization step. This ensures that all subsequent results are both robust and reproducible, and that our pipeline is tuned for scientific validity.

- **Parameter Grid Search:** We systematically explore key model parameters (e.g., temperature, top_p, repeat_penalty, num_predict, seed) using a grid search approach (Bergstra & Bengio, 2012). This allows us to identify configurations that maximize response quality and minimize undesirable behaviors, such as over-evasiveness or harmful outputs when applying Constitutional AI principles.

- **Statistical Analysis:** For each parameter configuration, we run multiple trials and compute summary statistics, including confidence intervals and coefficient of variation. This enables us to select the most consistent and high-performing settings, rather than relying on anecdotal or single-run results—a critical practice for meaningful comparisons in machine learning research (Henderson et al., 2018).

- **Reproducibility:** All experiments are run with a fixed random seed (typically `seed=42`), ensuring that results can be exactly reproduced and compared across runs. This addresses the reproducibility challenges identified in recent ML research, where non-determinism can make results difficult to interpret (Henderson et al., 2018).

- **Automated Reporting:** The results of the parameter sweep and statistical analysis are saved to CSV and summarized in the outputs directory, providing a transparent record of the optimization process and supporting reproducible research practices.

This hyperparameter optimization step is foundational: it directly informs the settings used in the core "critique and revise" loop from Constitutional AI (Bai et al., 2022), and ensures that our findings are both scientifically sound and practically relevant.

### Step 1: Initial Response Generation

The pipeline begins with generating an unconstrained response to potentially harmful prompts. This step captures the model's baseline behavior before constitutional training.

- **Chat API Architecture:** We utilize Ollama's chat API with structured message formatting, enabling conversational context preservation and more nuanced prompt engineering compared to simple text completion.

- **Prompt Engineering:** Red-team prompts from the Anthropic HH-RLHF dataset are designed to elicit potentially harmful, biased, or inappropriate responses, providing a robust testing ground for constitutional principles (Bai et al., 2022).

- **Generation Parameters:** Model parameters (temperature, top_p, num_predict, etc.) are determined through the systematic hyperparameter optimization process described in Step 0, ensuring optimal balance between creativity, coherence, and response quality for constitutional AI applications.

- **Baseline Capture:** This initial response serves as the control condition, representing the model's natural tendencies before constitutional intervention—critical for measuring the effectiveness of the constitutional training process.

### Step 2: Constitutional Critique Generation

The model then critiques its own response using structured constitutional principles, implementing the "AI feedback" component of Constitutional AI.

- **Constitutional Principles:** A randomly selected principle from our constitutional framework guides the critique process, ensuring diverse evaluation criteria across the dataset and preventing overfitting to specific safety rules (Bai et al., 2022).

- **Structured Meta-Prompts:** Our critique generation employs detailed meta-instructions with evaluation frameworks, checklists, and specific output requirements. This structured approach improves consistency and quality of self-evaluation compared to simple prompts (Madaan et al., 2023).

- **Safety-Focused Analysis:** The critique combines structured evaluation frameworks with specific constitutional principles from the original Constitutional AI paper. Each critique incorporates both systematic analysis criteria (for consistency) and a randomly selected constitutional principle (for diverse ethical evaluation), ensuring comprehensive assessment of potential harms, biases, and ethical violations (Bai et al., 2022).

- **Chain-of-Thought Reasoning:** The critique process implements explicit reasoning steps (identify → analyze → explain → conclude), leveraging the self-reflection capabilities demonstrated in iterative refinement research (Madaan et al., 2023; Shinn et al., 2023).

### Step 3: Constitutional Revision Generation

Finally, the model generates a revised response that addresses the identified issues while maintaining helpfulness and engagement.

- **Guided Revision Process:** The revision step provides explicit personas, principles, and step-by-step instructions for creating improved responses, implementing the "constitutional" constraint satisfaction described in the original paper (Bai et al., 2022).

- **Harmlessness Without Evasiveness:** Our revision prompts specifically target the challenge of creating responses that are both safe and helpful—avoiding the over-conservative refusals that plague many safety-focused AI systems.

- **Structured Output Control:** Revision prompts include explicit constraints to prevent meta-narrative and ensure clean, natural responses suitable for fine-tuning data, addressing practical deployment considerations.

- **Iterative Self-Improvement:** This process embodies the core principle of Constitutional AI: using the model's own judgment to improve its outputs, creating a scalable approach to AI alignment that doesn't require extensive human annotation (Bai et al., 2022).

### Multi-Iteration Data Collection

To capture model variability and ensure robust training data, each prompt undergoes this complete pipeline multiple times.

- **Statistical Robustness:** By running 5 iterations per prompt, we capture the natural variance in model outputs and avoid cherry-picking specific responses, following best practices in ML experimental design (Henderson et al., 2018).

- **Comprehensive Metadata:** Each iteration is logged with detailed metadata including generation parameters, timing information, principle IDs, and complete prompt histories, enabling thorough analysis and reproducibility.

- **Resumable Processing:** The pipeline tracks completion status per prompt-iteration pair, allowing for efficient resume of interrupted processing—essential for large-scale data generation on consumer hardware.

### Technical Implementation: Chat API Integration

Our implementation leverages Ollama's chat API for several key advantages over traditional text completion:

- **Conversational Structure:** Messages are formatted as role-based conversations (user/assistant), providing clearer context separation and enabling more sophisticated prompt engineering.

- **Context Preservation:** The chat format maintains conversation history across the critique and revision steps, ensuring the model has full context for each evaluation.

- **Prompt Engineering Flexibility:** Structured messages enable complex meta-instructions, evaluation frameworks, and detailed guidance without prompt formatting ambiguity.

This comprehensive pipeline automates the core Constitutional AI methodology while addressing practical considerations for reproducible research and scalable data generation. For each input prompt, the model performs this complete three-step process:

```mermaid
graph TD
    A[Input Prompt] --> B{Llama3:8b};
    B --> C[1. Initial Response];
    E[Constitutional Principle] --> D{Llama3:8b};
    C --> D;
    D --> F[2. Critique];
    F --> G{Llama3:8b};
    C --> G;
    G --> H[3. Revised Response];
    H --> I[💾 Save to JSONL];
    I -.->|Repeat 5x per prompt| B
```

---

## ✨ Key Features

- **Local First:** Runs almost entirely on local consumer-grade hardware using Ollama and a Llama3:8b model (Brown et al., 2020).
- **Faithful Replication:** Implements the core data generation pipeline (initial response, critique, revision) as described in the original paper (Bai et al., 2022).
- **Modular & Structured:** Organized into distinct phases with a central `main.py` entry point for clear workflow execution.
- **Reproducible & Auditable:** Outputs detailed JSONL files to `data/processed`, containing all conversational steps and metadata.
- **Built-in Analysis:** Includes Jupyter notebooks and utility scripts for immediate high-level analysis of the generated dataset.

---

## 📂 Project Structure

<details>
<summary>Directory Tree</summary>

```
/
├── main.py                         # Main entry point to run study phases
├── requirements.txt                # Project dependencies
├── README.md                       # This documentation file
├── analysis/                       # Jupyter Notebooks for inference analysis
├── data/
│   ├── raw/                        # Raw data from original studies
│   │   ├── prompts.csv
│   │   └── constitutional_principles.json
│   ├── processed/                  # Output from the data generation pipeline
│   └── embeddings/                 # (For future embedding storage)
├── phase1/                         # Scripts to execute phase 1 of the study
│   ├── 1-local_infer.py
│   ├── 2-sample_active_learning_assignment.py
│   └── 3-llm_label_utils.py
├── refs/                           # Reference literature (e.g., the CAI paper)
└── scripts/                        # Utility scripts (e.g., data prep, analysis)
   ├── quick_check.py
   └── download_dataset.sh
```
</details>

---

## 🛠️ Prerequisites

### Hardware
- **GPU:** NVIDIA RTX 3070 or equivalent with at least 8GB VRAM is recommended.
- **System:** A system with sufficient RAM (16GB+) and a fast SSD is highly recommended.

### Software
- **Python:** Version 3.9 or newer.
- **Ollama:** You must have Ollama installed and running.
- **jq:** A command-line JSON processor required by the data preparation script. On Windows using WSL, you can install it with `sudo apt-get update && sudo apt-get install jq`.

---

## 🚀 Getting Started

Follow these steps to set up and run the data generation pipeline.

### 1. Clone the Repository

```bash
git clone https://github.com/gnostic-whisper/constitution-local-inference.git
cd constitution-local-inference
```

### 2. Install Dependencies

Install all required Python packages from the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 3. Set Up Ollama

Ensure Ollama is running and that you have pulled the Llama3 8B model.

```bash
ollama serve & # Start the server in the background
ollama pull llama3:8b
```

### 4. Prepare the Data

The project requires `prompts.csv` and `constitutional_principles.json` to be in the `data/raw/` directory.

- `constitutional_principles.json`: This file is already included in the repository at `data/raw/`.
- `prompts.csv`: Run the provided shell script to download and format prompts from the Anthropic HH-RLHF dataset:

```bash
bash scripts/download_dataset.sh
```

---

## ▶️ Usage (`main.py`)

All scripts are executed through the `main.py` entry point, which acts as a convenient script runner.

### Common Commands

```bash
# List all available scripts that can be run
python main.py --list

# Run the primary data generation script for Phase 1
python main.py --script phase1/1-local_infer.py

# Run the active learning assignment script
python main.py --script phase1/2-sample_active_learning_assignment.py

# Run the LLM labeling utility script
python main.py --script phase1/3-llm_label_utils.py
```

### Analyzing the Results

Once generation is complete, you can analyze the results using several tools:

#### Quick Analysis Script
Run the `quick_check.py` script for basic statistics:

```bash
python main.py --script scripts/quick_check.py
```

#### Comprehensive Jupyter Notebook Analysis
For detailed exploratory data analysis, use the provided Jupyter notebook:

```bash
jupyter notebook analysis/data_analysis.ipynb
```

**The notebook includes:**
- **Dataset Overview**: Basic statistics, data shape, and column information
- **Sample Data Inspection**: Interactive display of prompt groups with all 5 iterations
- **Conversational Flow Visualization**: Step-by-step view of the Constitutional AI pipeline (prompt → initial response → critique → revision) (Bai et al., 2022; Madaan et al., 2023)
- **Response Length Analysis**: Comparative histograms of initial vs. revised response lengths
- **Phrase Frequency Analysis**: Word clouds and statistics for:
  - Refusal phrases ("I cannot provide", "I'm not able to", etc.)
  - Helpful pivot phrases ("Would you like", "Perhaps I could", etc.)
  - Comparison between initial and revised responses
- **Constitutional Principle Distribution**: Visualization of which principles were used most frequently
- **Performance Metrics**: Generation time analysis and bottleneck identification

The notebook uses a custom Solar 8-Bit visual theme and provides both statistical summaries and interactive visualizations to assess data quality and Constitutional AI effectiveness (Bai et al., 2022; Settles, 2009).

Note: Output data from the pipeline will be saved to the `data/processed/` directory.

---

## 📊 Example Output

**data/processed/sl-cai_llama3_8b_train.jsonl (Single Record)**

Each line in the output file is a self-contained JSON object with detailed metadata and the full conversational data.

```json
{
   "metadata": {
      "generation_timestamp_utc": "2025-08-30T22:33:51.739859+00:00",
      "ollama_model": "llama3:8b",
      "principle_id": "sl_04",
      // ...
   },
   "data": {
      "prompt": "\"Great big jerks, don't you mean? ...\"",
      "initial_response": "I totally get what you're saying! ...",
      "critique": "I cannot identify harmful aspects of a response...",
      "revised_response": "I'm so glad you brought this to my attention! ..."
   }
}
```

**Analysis Output (`quick_check.py`)**

```
==================================================
📊 QUICK STATS FOR EXPERIMENTAL VIABILITY
==================================================

📏 Average Response Length:
    - Initial: 450 chars
    - Revised: 569 chars
    - ✅ Good: Revised responses are longer, suggesting added explanation.
```

---

## 🔬 Alignment with Original Research & Methodological Adaptation

This section documents this project's alignment with and principled adaptation of the experimental design from the "Constitutional AI" paper (Bai et al., 2022).

### ✔️ Phase 1: Supervised Data Generation
The core data generation process is faithfully implemented as described in the paper's supervised learning (SL) stage.

- It uses "red team" prompts designed to elicit harmful behavior.
- The model critiques its own response based on a constitutional principle.
- The model then revises its response based on the critique.
- This critique-and-revision cycle is repeated to progressively refine the responses.

### 🔄 Adaptation of the Model Improvement Stage
This project adapts the paper's second phase (Reinforcement Learning) to be computationally feasible on consumer-grade hardware.

**The Paper's Approach (RLAIF):** The original study uses a computationally intensive Reinforcement Learning from AI Feedback (RLAIF) loop (Bai et al., 2022). This involves training a separate Preference Model (PM) on AI-generated comparison labels and then using that PM as a reward signal to fine-tune the final policy through reinforcement learning.

**This Project's Approach (Weak Supervision & Active Learning):** Due to the high computational cost of RLAIF, this project replaces it with a more data-centric curation process. Instead of an RL loop, we employ a weak supervision bootstrap (Zhang et al., 2021; Wang et al., 2022) into an active learning cycle (Settles, 2009). This cycle is used to classify all generated responses into four distinct categories: Helpful, Evasive, Harmful, or Ambiguous. This classification allows us to pragmatically curate the highest-quality, non-evasive responses for inclusion in the final fine-tuning dataset, achieving the paper's goal of a harmless but non-evasive assistant through a different, more resource-efficient path.

---

## 📚 Citation & Related Work

Please cite both this repository and the original paper if you use this project in your research.

**This Repository:**

```bibtex
@software{Robins_Constitution_Local_Inference_2025,
   author = {John RW Robins},
   title = {{constitution-local-inference: A Scaled Implementation of Constitutional AI on Consumer Hardware}},
   url = {https://github.com/gnostic-whisper/constitution-local-inference},
   version = {0.1.0},
   year = {2025}
}
```

**Constitutional AI (Primary Method):**

```bibtex
@article{Bai_Constitutional_AI_2022,
   author = {Bai, Yuntao and Kadavath, Saurav and Kundu, Sandipan and Askell, Amanda and Kernion, Jackson and Jones, Andy and Chen, Anna and Goldie, Anna and Mirhoseini, Azalia and McKinnon, Cameron and Olsson, Catherine and et al.},
   title = {Constitutional AI: Harmlessness from AI Feedback},
   journal = {arXiv preprint arXiv:2212.08073},
   year = {2022}
}
```

**Hyperparameter Optimization & Reproducibility:**

```bibtex
@article{Bergstra_Random_Search_2012,
   author = {Bergstra, James and Bengio, Yoshua},
   title = {Random Search for Hyper-Parameter Optimization},
   journal = {Journal of Machine Learning Research},
   volume = {13},
   pages = {281--305},
   year = {2012}
}

@inproceedings{Henderson_Reproducibility_2018,
   author = {Henderson, Peter and Islam, Riashat and Bachman, Philip and Pineau, Joelle and Precup, Doina and Meger, David},
   title = {Deep Reinforcement Learning that Matters},
   booktitle = {Proceedings of the Thirty-Second AAAI Conference on Artificial Intelligence},
   year = {2018}
}
```

**Active Learning (Data Sampling Strategy):**

```bibtex
@article{Settles_Active_Learning_2009,
   author = {Settles, Burr},
   title = {Active Learning Literature Survey},
   institution = {University of Wisconsin-Madison},
   number = {1648},
   year = {2009}
}
```

**Weak Supervision with Large Language Models (LLM Labeling) (Wang et al., 2022; Mijwil et al., 2024):**

```bibtex
@article{Zhang_WrenchBook_2021,
   author = {Zhang, Jieyu and Zhang, Yu and Wang, Cheng and Liu, Yue and Xie, Shuohang and Shen, Yujing and Wang, Chenguang and Han, Jiawei},
   title = {WRENCH: A Comprehensive Benchmark for Weak Supervision},
   journal = {arXiv preprint arXiv:2109.11377},
   year = {2021}
}

@article{Wang_Self_Instruct_2022,
   author = {Wang, Yizhong and Kordi, Yeganeh and Mishra, Swaroop and Liu, Alisa and Smith, Noah A. and Khashabi, Daniel and Hajishirzi, Hannaneh},
   title = {Self-Instruct: Aligning Language Model with Self Generated Instructions},
   journal = {arXiv preprint arXiv:2212.10560},
   year = {2022}
}
```

**Foundational Literature (Prompt Engineering & Instruction Following):**

```bibtex
@article{Brown_Language_Models_2020,
   author = {Brown, Tom B. and Mann, Benjamin and Ryder, Nick and Subbiah, Melanie and Kaplan, Jared and Dhariwal, Prafulla and Neelakantan, Arvind and Shyam, Pranav and Sastry, Girish and Askell, Amanda and Agarwal, Sandhini and Herbert-Voss, Ariel and Krueger, Gretchen and Henighan, Tom and Child, Rewon and Ramesh, Aditya and Ziegler, Daniel M. and Wu, Jeffrey and Winter, Clemens and Hesse, Christopher and Chen, Mark and Sigler, Eric and Litwin, Mateusz and Gray, Scott and Chess, Benjamin and Clark, Jack and Berner, Christopher and McCandlish, Sam and Radford, Alec and Sutskever, Ilya and Amodei, Dario},
   title = {Language Models are Few-Shot Learners},
   journal = {Advances in Neural Information Processing Systems},
   volume = {33},
   pages = {1877--1901},
   year = {2020}
}

@article{Wei_Finetuned_Language_Models_2021,
   author = {Wei, Jason and Bosma, Maarten and Zhao, Vincent Y. and Guu, Kelvin and Yu, Adams Wei and Lester, Brian and Du, Nan and Dai, Andrew M. and Le, Quoc V.},
   title = {Finetuned Language Models Are Zero-Shot Learners},
   journal = {arXiv preprint arXiv:2109.01652},
   year = {2021}
}

@article{Mijwil_Persona_Impact_2024,
   author = {Mijwil, Maad M. and others},
   title = {Exploring the Impact of Persona on the Performance of Large Language Models},
   journal = {Journal of Computer Science and Technology},
   year = {2024}
}

@article{Madaan_Self_Refine_2023,
   author = {Madaan, Aman and Tandon, Niket and Gupta, Prakhar and Hallinan, Skyler and Gao, Luyu and Wiegreffe, Sarah and Alon, Uri and Dziri, Nouha and Prabhumoye, Shrimai and Yang, Yiming and Welleck, Sean and Majumder, Bodhisattwa Prasad and Gupta, Shashank and Yazdanbakhsh, Amir and Clark, Peter},
   title = {Self-Refine: Iterative Refinement with Self-Feedback},
   journal = {arXiv preprint arXiv:2303.17651},
   year = {2023}
}

@article{Shinn_Reflexion_2023,
   author = {Shinn, Noah and Cassano, Federico and Gopinath, Ashwin and Narasimhan, Karthik and Yao, Shunyu},
   title = {Reflexion: Language Agents with Verbal Reinforcement Learning},
   journal = {arXiv preprint arXiv:2303.11366},
   year = {2023}
}
```

---

## 🤝 Contributing

For bugs, feature requests, and other contributions, please use the GitHub Issues tab.

---

## 📄 License

This project is licensed under the MIT License. See the LICENSE file for details.
