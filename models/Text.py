class_names_5 = [
    "Neutral (student in class).",
    "Enjoyment (student in class).",
    "Confusion (student in class).",
    "Fatigue (student in class).",
    "Distraction (student in class)."
]

class_names_with_context_5 = [
    "A student shows a neutral learning state in a classroom.",
    "A student shows enjoyment while learning in a classroom.",
    "A student shows confusion during learning in a classroom.",
    "A student shows fatigue during learning in a classroom.",
    "A student shows distraction and is not focused in a classroom."
]

class_descriptor_5_only_face = [
    "A student has a neutral face with relaxed mouth, open eyes, and calm eyebrows.",
    "A student looks happy with a slight smile, bright eyes, and relaxed eyebrows.",
    "A student looks confused with furrowed eyebrows, a puzzled look, and slightly open mouth.",
    "A student looks tired with drooping eyelids, frequent yawning, and a sleepy face.",
    "A student looks distracted with unfocused eyes and a wandering gaze away from the lesson."
]

class_descriptor_5_only_body = [
    "A student sits still with an upright posture and hands on the desk, showing a neutral learning state.",
    "A student leans slightly forward with an open, engaged posture, showing enjoyment in learning.",
    "A student tilts the head and leans in, hand on chin, showing confusion while trying to understand.",
    "A student slouches with shoulders dropped and head lowered, showing fatigue during class.",
    "A student shifts around, turns away from the desk, or looks sideways, showing distraction and low focus."
]

class_descriptor_5 = [
    "A student looks neutral and calm in class, with a relaxed face and steady gaze, quietly watching the lecture or reading notes.",
    "A student shows enjoyment while learning, with a gentle smile and bright eyes, appearing engaged and interested in the lesson.",
    "A student looks confused in class, with furrowed eyebrows and a puzzled expression, focusing on the material as if trying to understand.",
    "A student appears fatigued in class, with drooping eyelids and yawning, head slightly lowered, showing low energy.",
    "A student is distracted in class, frequently looking away from the lesson, scanning around, and not paying attention to learning materials."
]

# CLIP-Optimized Prompt Ensemble (RAER 5 classes)
# Designed for robustness across different environments (classroom/home/library/online)
# Each class: 12 prompts (short, CLIP-friendly, emotion-focused)

prompt_ensemble_5 = [
    # ---------------------- NEUTRAL ----------------------
    [
        "a photo of a person with a neutral expression",
        "a person looks calm and emotionally neutral",
        "a relaxed face with no strong emotion",
        "a neutral mood, steady gaze, relaxed eyebrows",
        "a person sitting still with a calm posture",
        "a person quietly paying attention",
        "a normal resting face, calm and composed",
        "a person looking forward with a neutral look",
        "no smile, no frown, neutral facial expression",
        "a focused but emotionless face",
        "a person watching or listening calmly",
        "a neutral learning state, calm and steady"
    ],

    # ---------------------- ENJOYMENT ----------------------
    [
        "a photo of a person smiling with enjoyment",
        "a happy expression with bright eyes",
        "a gentle smile, positive mood",
        "a person looks engaged and pleased",
        "a cheerful face, relaxed and confident",
        "a person enjoying the activity",
        "a warm smile and lively gaze",
        "a positive emotion, interested and excited",
        "a person looks motivated and happy",
        "a person reacting with pleasant surprise",
        "a joyful expression while learning",
        "a friendly smile, energetic and engaged"
    ],

    # ---------------------- CONFUSION ----------------------
    [
        "a photo of a person looking confused",
        "a puzzled expression with furrowed eyebrows",
        "a confused face, trying to understand",
        "a person looks uncertain and questioning",
        "a person staring with a puzzled look",
        "a confused reaction, hesitant and unsure",
        "a person looks lost and confused",
        "eyebrows knitted, confused and thinking hard",
        "a confused expression, slightly open mouth",
        "a person struggling to comprehend",
        "a person looks doubtful and perplexed",
        "confusion during learning, trying to figure it out"
    ],

    # ---------------------- FATIGUE ----------------------
    [
        "a photo of a tired person with low energy",
        "a sleepy face with drooping eyelids",
        "a person yawning and looking exhausted",
        "fatigue expression, slow and drowsy",
        "a person looks worn out and sleepy",
        "a tired face, eyes half closed",
        "a person slouching with a fatigued posture",
        "low energy, head lowered, sleepy mood",
        "a person struggling to stay awake",
        "a tired expression, weak attention",
        "fatigue during learning, exhausted and slow",
        "a person looks drained and inattentive from tiredness"
    ],

    # ---------------------- DISTRACTION ----------------------
    [
        "a photo of a distracted person not paying attention",
        "a person looking away with an unfocused gaze",
        "a wandering gaze, easily distracted",
        "a person mentally absent and inattentive",
        "a person turning sideways, distracted posture",
        "a person scanning around instead of focusing",
        "a person unfocused and not engaged",
        "a distracted expression, attention drifting",
        "a person checking something else and ignoring the task",
        "a person daydreaming and inattentive",
        "distraction during learning, not focused",
        "a person looking around with low concentration"
    ],
]

# ======================================================================
# Helper: trả về (class_names, input_text) dùng cho mô hình
# ======================================================================

def get_class_info(args):
    """
    Trả về:
        class_names: danh sách tên class ngắn gọn (dùng để hiển thị / vẽ confusion matrix)
        input_text : danh sách prompt đưa vào PromptLearner / TextEncoder

    args.text_type có 3 lựa chọn:
        - 'class_names'
        - 'class_names_with_context'
        - 'class_descriptor'
        - 'prompt_ensemble'
    """

    dataset = getattr(args, "dataset", "RAER")

    if dataset.upper() != "RAER":
        raise ValueError(f"get_class_info hiện mới hỗ trợ dataset RAER, nhưng nhận '{dataset}'")

    text_type = getattr(args, "text_type", "class_descriptor")

    if text_type == "class_names":
        class_names = class_names_5
        input_text = class_names_5

    elif text_type == "class_names_with_context":
        class_names = class_names_5
        input_text = class_names_with_context_5

    elif text_type == "class_descriptor":
        class_names = class_names_5
        input_text = class_descriptor_5
        
    elif text_type == "prompt_ensemble":
        class_names = class_names_5
        # Flatten the list of lists into a single list for tokenization
        # e.g., [N1, N2, N3, E1, E2, E3, ...] -> 15 prompts
        input_text = [item for sublist in prompt_ensemble_5 for item in sublist]

    else:
        raise ValueError(f"Unknown text_type: {text_type}")

    return class_names, input_text
