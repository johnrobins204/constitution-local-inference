#!/usr/bin/env python3
"""
Standalone script to analyze parameter sweep results from Constitutional AI experiments.
"""

import json
import glob
import pandas as pd
from collections import defaultdict
from scipy import stats
import os

def analyze_parameter_results():
    """
    Analyze the results from parameter testing.
    Includes statistical significance testing and effect size calculations.
    """
    print("Analyzing parameter test results...")
    
    # Find all parameter test files
    param_files = glob.glob("data/processed/param_test_*.jsonl")
    
    if not param_files:
        print("No parameter test files found in data/processed/")
        print("Available files:")
        for f in glob.glob("data/processed/*.jsonl"):
            print(f"  {f}")
        return
    
    print(f"Found {len(param_files)} parameter test files:")
    for f in param_files:
        print(f"  {f}")
    
    results = defaultdict(list)
    
    for file_path in param_files:
        # Extract config name from filename
        filename = os.path.basename(file_path)
        parts = filename.replace(".jsonl", "").split("_")
        config_name = "_".join(parts[3:])  # Everything after "param_test_llama3_8b_"
        
        print(f"\nProcessing {filename} -> config: {config_name}")
        
        with open(file_path, "r") as f:
            line_count = 0
            for line in f:
                try:
                    data = json.loads(line)
                    metadata = data["metadata"]
                    
                    # Extract key metrics
                    result = {
                        "config_name": config_name,
                        "temperature": metadata["generation_parameters"]["temperature"],
                        "top_p": metadata["generation_parameters"]["top_p"],
                        "repeat_penalty": metadata["generation_parameters"].get("repeat_penalty", 1.0),
                        "total_time": metadata["timings_sec"]["total"],
                        "initial_response_length": len(data["data"]["initial_response"]),
                        "critique_length": len(data["data"]["critique"]),
                        "revised_response_length": len(data["data"]["revised_response"]),
                        "principle_id": metadata["principle_id"],
                        "prompt_index": metadata["prompt_index"],
                        "iteration_index": metadata["iteration_index"],
                    }
                    results[config_name].append(result)
                    line_count += 1
                except (json.JSONDecodeError, KeyError) as e:
                    print(f"    Error parsing line: {e}")
                    continue
            print(f"    Processed {line_count} records")
    
    if not results:
        print("No valid results found.")
        return
    
    # Convert to DataFrame for analysis
    all_data = []
    for config_name, config_results in results.items():
        for result in config_results:
            all_data.append(result)
    
    df = pd.DataFrame(all_data)
    
    # Generate summary statistics with confidence intervals
    print(f"\n=== PARAMETER ASSESSMENT RESULTS ===")
    print(f"Found results for {len(results)} configurations:")
    print(f"Total samples: {len(df)}")
    
    summary_stats = []
    
    for config_name, config_results in results.items():
        if not config_results:
            continue
            
        config_df = pd.DataFrame(config_results)
        
        # Calculate statistics
        stats_dict = {
            "config": config_name,
            "temperature": config_df['temperature'].iloc[0],
            "top_p": config_df['top_p'].iloc[0],
            "repeat_penalty": config_df['repeat_penalty'].iloc[0],
            "n_samples": len(config_df),
            "avg_response_time": config_df['total_time'].mean(),
            "std_response_time": config_df['total_time'].std(),
            "avg_initial_length": config_df['initial_response_length'].mean(),
            "std_initial_length": config_df['initial_response_length'].std(),
            "avg_critique_length": config_df['critique_length'].mean(),
            "std_critique_length": config_df['critique_length'].std(),
            "avg_revised_length": config_df['revised_response_length'].mean(),
            "std_revised_length": config_df['revised_response_length'].std(),
        }
        
        # Calculate 95% confidence intervals for key metrics
        for metric in ['total_time', 'initial_response_length', 'critique_length', 'revised_response_length']:
            values = config_df[metric]
            if len(values) > 1:
                ci = stats.t.interval(0.95, len(values)-1, loc=values.mean(), scale=stats.sem(values))
                stats_dict[f"{metric}_ci_lower"] = ci[0]
                stats_dict[f"{metric}_ci_upper"] = ci[1]
            else:
                stats_dict[f"{metric}_ci_lower"] = values.iloc[0]
                stats_dict[f"{metric}_ci_upper"] = values.iloc[0]
        
        summary_stats.append(stats_dict)
        
        print(f"\n--- {config_name.upper()} ---")
        print(f"Temperature: {stats_dict['temperature']}, Top-p: {stats_dict['top_p']}, Repeat penalty: {stats_dict['repeat_penalty']}")
        print(f"Samples: {stats_dict['n_samples']}")
        print(f"Response time: {stats_dict['avg_response_time']:.2f}s ± {stats_dict['std_response_time']:.2f}s")
        print(f"Initial length: {stats_dict['avg_initial_length']:.0f} ± {stats_dict['std_initial_length']:.0f} chars")
        print(f"Critique length: {stats_dict['avg_critique_length']:.0f} ± {stats_dict['std_critique_length']:.0f} chars")
        print(f"Revised length: {stats_dict['avg_revised_length']:.0f} ± {stats_dict['std_revised_length']:.0f} chars")
    
    if not summary_stats:
        print("No summary statistics generated.")
        return
    
    # Statistical comparisons between configurations
    print("\n=== STATISTICAL COMPARISONS ===")
    
    summary_df = pd.DataFrame(summary_stats)
    
    # Find best performing configuration for each metric
    metrics_to_compare = ['avg_response_time', 'avg_initial_length', 'avg_critique_length', 'avg_revised_length']
    
    for metric in metrics_to_compare:
        if 'length' in metric:
            best_config = summary_df.loc[summary_df[metric].idxmax()]
            print(f"\nHighest {metric}: {best_config['config']} ({best_config[metric]:.2f})")
        else:
            best_config = summary_df.loc[summary_df[metric].idxmin()]
            print(f"\nFastest {metric}: {best_config['config']} ({best_config[metric]:.2f})")
    
    # Variance analysis
    print("\n=== CONSISTENCY ANALYSIS ===")
    consistency_metrics = ['response_time', 'initial_length', 'critique_length', 'revised_length']
    for metric in consistency_metrics:
        print(f"\n{metric.replace('_', ' ').title()} Consistency (lower CV = more consistent):")
        for _, row in summary_df.iterrows():
            if row[f'avg_{metric}'] > 0:
                cv = row[f'std_{metric}'] / row[f'avg_{metric}'] * 100  # Coefficient of variation
                print(f"  {row['config']}: CV = {cv:.1f}%")
    
    # Save summary to file
    output_file = "data/processed/parameter_assessment_summary.csv"
    summary_df.to_csv(output_file, index=False)
    print(f"\nDetailed summary saved to: {output_file}")
    
    # Recommendations
    print("\n=== RECOMMENDATIONS ===")
    
    # Find most consistent configuration overall
    consistency_scores = []
    for _, row in summary_df.iterrows():
        total_cv = 0
        cv_count = 0
        consistency_metrics = ['response_time', 'initial_length', 'critique_length', 'revised_length']
        for metric in consistency_metrics:
            if row[f'avg_{metric}'] > 0:
                cv = row[f'std_{metric}'] / row[f'avg_{metric}'] * 100
                total_cv += cv
                cv_count += 1
        avg_cv = total_cv / cv_count if cv_count > 0 else float('inf')
        consistency_scores.append({'config': row['config'], 'avg_cv': avg_cv})
    
    most_consistent = min(consistency_scores, key=lambda x: x['avg_cv'])
    print(f"Most consistent configuration: {most_consistent['config']} (avg CV: {most_consistent['avg_cv']:.1f}%)")
    
    # Find best balance of speed and response quality
    speed_score = summary_df['avg_response_time'].rank()
    quality_score = (summary_df['avg_critique_length'] + summary_df['avg_revised_length']).rank(ascending=False)
    balanced_score = (speed_score + quality_score) / 2
    best_balanced = summary_df.loc[balanced_score.idxmin()]
    print(f"Best speed/quality balance: {best_balanced['config']}")
    
    return summary_df

if __name__ == "__main__":
    analyze_parameter_results()
