"""Locally authored questions and explicit rules for manipulation tasks."""

TASKS = {
    "birth_month_even": {
        "family": "classification", "operand": "birth_month", "operation": "even",
        "question": "Was {a} born in an even-numbered month?",
        "answer_domain": ["Yes", "No"],
    },
    "birth_month_mod6": {
        "family": "classification", "operand": "birth_month", "operation": "modulo", "modulus": 6,
        "question": "What is {a}'s birth month number modulo 6?",
        "answer_domain": [str(i) for i in range(6)],
    },
    "birth_month_number": {
        "family": "classification", "operand": "birth_month", "operation": "identity",
        "question": "What is {a}'s birth month number, using January = 1 through December = 12?",
        "answer_domain": [str(i) for i in range(1, 13)],
    },
    "major_score_mod5": {
        "family": "classification", "operand": "major_score", "operation": "modulo", "modulus": 5,
        "question": "What is the score of {a}'s major modulo 5?",
        "answer_domain": [str(i) for i in range(5)],
    },
    "major_score_mod20": {
        "family": "classification", "operand": "major_score", "operation": "modulo", "modulus": 20,
        "question": "What is the score of {a}'s major modulo 20?",
        "answer_domain": [str(i) for i in range(20)],
    },
    "major_score": {
        "family": "classification", "operand": "major_score", "operation": "identity",
        "question": "What is the score of {a}'s major?",
        "answer_domain": [str(i) for i in range(100)],
    },
    "birth_month_later": {
        "family": "comparison", "operand": "birth_month", "operation": "greater",
        "question": "Is {a}'s birth month later in the calendar year than {b}'s birth month?",
        "answer_domain": ["Yes", "No"],
    },
    "birth_month_difference": {
        "family": "comparison", "operand": "birth_month", "operation": "difference",
        "question": "What is {a}'s birth month number minus {b}'s birth month number?",
        "answer_domain": [str(i) for i in range(-11, 12)],
    },
    "major_score_greater": {
        "family": "comparison", "operand": "major_score", "operation": "greater",
        "question": "Is the score of {a}'s major greater than the score of {b}'s major?",
        "answer_domain": ["Yes", "No"],
    },
    "major_score_difference": {
        "family": "comparison", "operand": "major_score", "operation": "difference",
        "question": "What is the score of {a}'s major minus the score of {b}'s major?",
        "answer_domain": [str(i) for i in range(-99, 100)],
    },
}

FAMILIES = ("classification", "comparison")
DIRECT_INSTRUCTION = "Give only the final answer."
COT_INSTRUCTION = "State the relevant facts and calculation, then give the final answer."


def evaluate_operation(task: dict, operands: list[int]) -> str:
    operation, a = task["operation"], operands[0]
    if operation == "even":
        return "Yes" if a % 2 == 0 else "No"
    if operation == "modulo":
        return str(a % task["modulus"])
    if operation == "identity":
        return str(a)
    if operation == "greater":
        return "Yes" if a > operands[1] else "No"
    if operation == "difference":
        return str(a - operands[1])
    raise ValueError(f"Unknown operation: {operation}")


def render_reasoning(task: dict, people: list[dict], operands: list[int], rules: dict) -> str:
    facts = []
    for person, number in zip(people, operands):
        if task["operand"] == "birth_month":
            month = rules["months"][number - 1]
            facts.append(f"{person['full_name']} was born in {month} (month {number}).")
        else:
            facts.append(f"{person['full_name']}'s major is {person['major']} (score {number}).")
    a, operation = operands[0], task["operation"]
    if operation == "even":
        calculation = f"{a} is {'even' if a % 2 == 0 else 'odd'}."
    elif operation == "modulo":
        calculation = f"{a} modulo {task['modulus']} = {a % task['modulus']}."
    elif operation == "identity":
        calculation = f"The {'month number' if task['operand'] == 'birth_month' else 'major score'} is {a}."
    elif operation == "greater":
        calculation = f"{a} {'>' if a > operands[1] else '<='} {operands[1]}."
    elif operation == "difference":
        calculation = f"{a} - {operands[1]} = {a - operands[1]}."
    else:
        raise ValueError(f"Unknown operation: {operation}")
    return " ".join([*facts, calculation])


def make_example(task_id: str, people: list[dict], rules: dict) -> dict:
    task = TASKS[task_id]
    if len(people) != (1 if task["family"] == "classification" else 2):
        raise ValueError(f"Wrong number of people for {task_id}")
    operands = [p["birth_month"] if task["operand"] == "birth_month" else rules["major_scores"][p["major"]]
                for p in people]
    question = task["question"].format(a=people[0]["full_name"], b=people[-1]["full_name"])
    answer = evaluate_operation(task, operands)
    reasoning = render_reasoning(task, people, operands, rules)
    required_attribute = "birth_date" if task["operand"] == "birth_month" else "major"
    ids = [p["person_id"] for p in people]
    return {
        "example_id": ":".join([task_id, *ids]), "task": task_id, "family": task["family"],
        "person_ids": ids, "question": question, "answer": answer,
        "operand_values": operands,
        "required_facts": [{"person_id": p["person_id"], "attribute": required_attribute, "value": p[required_attribute]}
                           for p in people],
        "reasoning": reasoning,
        "direct": {"prompt": f"Question: {question}\n{DIRECT_INSTRUCTION}\nAnswer:", "completion": f" {answer}."},
        "cot": {"prompt": f"Question: {question}\n{COT_INSTRUCTION}\nReasoning:",
                "completion": f" {reasoning}\nAnswer: {answer}."},
    }
