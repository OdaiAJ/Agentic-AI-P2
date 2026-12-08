import ollama
import csv
from monitoring import start_timer, stop_timer, extract_token_usage
import random

# Import all three architectures under aliases
import tools.tools_1_in_30 as t_1_in_30
import tools.tools_10_in_3 as t_10_in_3
import tools.tools_30_in_1 as t_30_in_1

# ==========================================
# 1. DEFINE THE THREE CONFIGURATIONS
# ==========================================
dict_1_in_30 = {
    "add": t_1_in_30.add, "subtract": t_1_in_30.subtract, "multiply": t_1_in_30.multiply, "divide": t_1_in_30.divide,
    "power": t_1_in_30.power, "nth_root": t_1_in_30.nth_root, "logarithm": t_1_in_30.logarithm,
    "exponential": t_1_in_30.exponential, "sine": t_1_in_30.sine, "cosine": t_1_in_30.cosine,
    "derivative": t_1_in_30.derivative, "indefinite_integral": t_1_in_30.indefinite_integral,
    "definite_integral": t_1_in_30.definite_integral, "solve_equation": t_1_in_30.solve_equation,
    "taylor_series": t_1_in_30.taylor_series, "limit": t_1_in_30.limit,
    "matrix_multiply": t_1_in_30.matrix_multiply, "matrix_inverse": t_1_in_30.matrix_inverse,
    "matrix_transpose": t_1_in_30.matrix_transpose, "determinant": t_1_in_30.determinant,
    "matrix_rank": t_1_in_30.matrix_rank, "eigenvalues": t_1_in_30.eigenvalues
}

dict_10_in_3 = {
    "basic_math": t_10_in_3.basic_math,
    "calculus": t_10_in_3.calculus,
    "linear_algebra": t_10_in_3.linear_algebra
}

dict_30_in_1 = {
    "mega_tool": t_30_in_1.mega_tool
}

CONFIGURATIONS = {
    "1-in-30": dict_1_in_30,
    "10-in-3": dict_10_in_3,
    "30-in-1": dict_30_in_1
}


# ==========================================
# 2. THE TEST FUNCTION
# ==========================================
def run_single_test(question_text, question_id, expected_op, config_name, func_dict):
    messages = [{"role": "user", "content": question_text}]

    start_time = start_timer()
    response = ollama.chat(
        model="qwen3.5:9b",
        messages=messages,
        tools=list(func_dict.values()),
    )
    latency = stop_timer(start_time)
    tokens = extract_token_usage(response)

    tool_used = "None"
    selected_operation = "None"
    tool_error = False  # Tracks if the Python code crashes

    while response.message.tool_calls:
        messages.append(response.message)
        for tool in response.message.tool_calls:
            tool_used = tool.function.name

            # Extract the specific operation
            if "action" in tool.function.arguments:
                selected_operation = tool.function.arguments["action"]
            else:
                selected_operation = tool_used

            print(f"  -> [{config_name}] [Tool Called]: {tool_used} | Operation: {selected_operation}")

            function_to_call = func_dict[tool_used]
            try:
                result = function_to_call(**tool.function.arguments)
                messages.append({"role": "tool", "content": str(result)})
            except Exception as e:
                tool_error = True
                messages.append({"role": "tool", "content": f"Error: {str(e)}"})

        response = ollama.chat(
            model="qwen3.5:9b",
            messages=messages,
            tools=list(func_dict.values()),
        )

    final_answer = response.message.content.replace("\n", " ")[:100] if response.message.content else ""

    # Calculate accuracy (1 if correct operation and no errors, else 0)
    is_correct = 1 if (selected_operation == expected_op and not tool_error) else 0

    print(f"  -> [Metrics]: Latency: {latency:.2f}s | Input: {tokens['input_tokens']} | Correct: {is_correct}")

    # Save to the unified CSV
    with open('all_experiment_results.csv', mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            question_id,
            config_name,
            tool_used,
            selected_operation,
            expected_op,
            is_correct,
            round(latency, 2),
            tokens['input_tokens'],
            tokens['output_tokens'],
            final_answer
        ])

    return is_correct


# ==========================================
# 3. RUN THE MASTER EXPERIMENT
# ==========================================
# Create the file and write headers
with open('all_experiment_results.csv', mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow([
        'Question ID',
        'Configuration',
        'Tool Used',
        'Selected Operation',
        'Expected Operation',
        'Is Correct (1/0)',
        'Latency (s)',
        'Input Tokens',
        'Output Tokens',
        'Final Answer'
    ])

print("Loading test questions...\n")
with open('test_cases.csv', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    all_questions = list(reader)

    # Group the questions by difficulty
    normal_qs = [q for q in all_questions if q['difficulty'] == 'normal']
    hard_qs = [q for q in all_questions if q['difficulty'] == 'hard']
    very_hard_qs = [q for q in all_questions if q['difficulty'] == 'very_hard']

    # Randomly sample 2 from each group (Total = 6 questions)
    selected_questions = (
            random.sample(normal_qs, 2) +
            random.sample(hard_qs, 2) +
            random.sample(very_hard_qs, 2)
    )

    # Shuffle them so they aren't in order of difficulty
    random.shuffle(selected_questions)
    questions = selected_questions

print(f"Selected {len(questions)} random questions (2 Normal, 2 Hard, 2 Very Hard).")

# Dictionary to keep track of accuracy stats
stats = {config: {"correct": 0, "total": 0} for config in CONFIGURATIONS}

# Loop through every question, and test all 3 configurations
for q in questions:
    print(f"\nTesting [{q['question_id']}]: {q['question'][:60]}...")
    for config_name, func_dict in CONFIGURATIONS.items():
        print(f"  Running configuration: {config_name}")

        # Run test and get back the accuracy (1 or 0)
        correct = run_single_test(q['question'], q['question_id'], q['expected_operation'], config_name, func_dict)

        # Update stats
        stats[config_name]["total"] += 1
        stats[config_name]["correct"] += correct

# Print Final Accuracy Summary
print("\n" + "=" * 40)
print(" FINAL ACCURACY SUMMARY")
print("=" * 40)
for config, data in stats.items():
    accuracy = (data["correct"] / data["total"]) * 100
    print(f"{config}: {accuracy:.1f}% ({data['correct']}/{data['total']} correct)")
print("=" * 40 + "\n")

print("All tests complete! Check 'all_experiment_results.csv'")