class_names_5 = [
'Neutrality in learning state.',
'Enjoyment in learning state.',
'Confusion in learning state.',
'Fatigue in learning state.',
'Distraction.'
]

class_names_with_context_5 = [
'an expression of Neutrality in learning state.',
'an expression of Enjoyment in learning state.',
'an expression of Confusion in learning state.',
'an expression of Fatigue in learning state.',
'an expression of Distraction.'
]


##### onlyface
class_descriptor_5_only_face = [
'Relaxed mouth,open eyes,neutral eyebrows,smooth forehead,natural head position.',

'Upturned mouth,sparkling or slightly squinted eyes,raised eyebrows,relaxed forehead.',

'Furrowed eyebrows, slightly open mouth, squinting or narrowed eyes, tensed forehead.',

'Mouth opens in a yawn, eyelids droop, head tilts forward.',

'Averted gaze or looking away, restless or fidgety posture, shoulders shift restlessly.'
]

##### with_context - IMPROVED VERSION
# Key changes:
# - Neutrality: Emphasize "actively engaged", "focused attention", "stable"
# - Distraction: Emphasize "disengaged", "wandering", "external stimuli"
class_descriptor_5 = [
# Neutrality - Emphasize active engagement and focus
'Relaxed mouth, open eyes, neutral eyebrows, steady gaze on learning materials, actively engaged with content, stable and attentive body posture.',

# Enjoyment - Keep original (working well)
'Upturned mouth corners, sparkling eyes, relaxed eyebrows, focused on course content, or occasionally nodding in agreement.',

# Confusion - Keep original (working well)
'Furrowed eyebrows, slightly open mouth, wandering or puzzled gaze, chin rests on the palm, or eyes lock on learning material.',

# Fatigue - Keep original (working well)
'Mouth opens in a yawn, eyelids droop, head tilts forward, eyes lock on learning material, or hand writing.',

# Distraction - Emphasize disengagement and external focus
'Shifting eyes away from materials, restless or fidgety posture, unfocused expression, frequently checking phone or looking elsewhere, disengaged from learning content.'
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
    """

    dataset = getattr(args, "dataset", "RAER")

    if dataset.upper() != "RAER":
        # Nếu sau này bạn có thêm dataset khác thì xử lý thêm ở đây
        raise ValueError(f"get_class_info hiện mới hỗ trợ dataset RAER, nhưng nhận '{dataset}'")

    # Mặc định tất cả đều dùng 5 class của RAER
    # class_names_5, class_names_with_context_5, class_descriptor_5
    text_type = getattr(args, "text_type", "class_descriptor")

    if text_type == "class_names":
        # input_text = chính tên class (rất ngắn, kiểu "Neutrality in learning state.")
        class_names = class_names_5
        input_text = class_names_5

    elif text_type == "class_names_with_context":
        # input_text = câu 'an expression of ...' (có chút ngữ cảnh)
        class_names = class_names_5
        input_text = class_names_with_context_5

    elif text_type == "class_descriptor":
        # input_text = mô tả chi tiết (dài nhất, chứa nhiều visual cues)
        class_names = class_names_5
        input_text = class_descriptor_5

    else:
        raise ValueError(f"text_type '{text_type}' không hợp lệ. Chọn: class_names, class_names_with_context, class_descriptor")

    return class_names, input_text
