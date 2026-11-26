VEHICLE_CLASS_IDS = {2, 3, 5, 7}


def get_traffic_density(vehicle_count):
    if vehicle_count < 3:
        return "LOW"
    if vehicle_count < 8:
        return "MEDIUM"
    return "HIGH"


def get_vehicle_count_and_confidence(detected_classes, detected_confidences):
    vehicle_count = 0
    vehicle_confidences = []
    for class_id, confidence in zip(detected_classes, detected_confidences):
        if int(class_id) in VEHICLE_CLASS_IDS:
            vehicle_count += 1
            vehicle_confidences.append(float(confidence))
    mean_confidence = (
        sum(vehicle_confidences) / len(vehicle_confidences)
        if vehicle_confidences else 0.0
    )
    return vehicle_count, mean_confidence


def get_frame_interval(fps, seconds_per_sample):
    if not fps or fps <= 0:
        fps = 25
    seconds = max(1, min(5, int(seconds_per_sample)))
    return max(1, round(fps * seconds))


def should_log_emergency_verification(current_analysis_id, logged_id):
    return bool(current_analysis_id) and current_analysis_id != logged_id
