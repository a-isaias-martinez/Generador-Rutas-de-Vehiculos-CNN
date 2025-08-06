import cv2
import numpy as np
import time
from openvino import Core

MIN_CONFIDENCE = 0.8  
MAX_IOU = 0.3  

class_names = {
    0: "vehicle",
    1: "obstacle1",
    2: "obstacle2",
    3: "trafficlight"  # se descarta
}

# Zona destino (x1, y1, x2, y2)
goal_box = (500, 50, 600, 150)

ie = Core()
model = ie.read_model(model="/home/aisaias/Documentos/Codes/Prueba/Trayectorias/modeloCars/CarsOVModel/best.xml")

compiled_model = ie.compile_model(
    model=model,
    device_name="GPU",
    config={
        "PERFORMANCE_HINT": "LATENCY",
        "GPU_ENABLE_LOOP_UNROLLING": "NO",
        "GPU_DISABLE_WINOGRAD_CONVOLUTION": "YES"
    }
)

input_layer = next(iter(compiled_model.inputs))
output_layer = next(iter(compiled_model.outputs))
input_shape = input_layer.shape
height, width = input_shape[2], input_shape[3]

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def non_max_suppression(detections=0.8, iou_threshold=0.3):
    if len(detections) == 0:
        return []
    detections = np.array(detections)
    sorted_indices = np.argsort(detections[:, 4])[::-1]
    keep = []
    while sorted_indices.size > 0:
        current = sorted_indices[0]
        keep.append(current)
        current_box = detections[current, :4]
        other_boxes = detections[sorted_indices[1:], :4]
        x1 = np.maximum(current_box[0], other_boxes[:, 0])
        y1 = np.maximum(current_box[1], other_boxes[:, 1])
        x2 = np.minimum(current_box[2], other_boxes[:, 2])
        y2 = np.minimum(current_box[3], other_boxes[:, 3])
        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area_current = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
        area_others = (other_boxes[:, 2] - other_boxes[:, 0]) * (other_boxes[:, 3] - other_boxes[:, 1])
        union = area_current + area_others - intersection
        iou = intersection / union
        sorted_indices = sorted_indices[1:][iou < iou_threshold]
    return detections[keep]

def process_results(results, frame):
    outputs = np.squeeze(results)
    if outputs.ndim == 1:
        outputs = np.expand_dims(outputs, axis=0)

    detections = []
    centers = {"vehicle": None, "obstacles": []}

    for det in outputs:
        if det.size < 6:
            continue
        conf = det[4]
        if conf >= MIN_CONFIDENCE:
            class_id = int(det[5])
            if class_id == 3:
                continue  # Ignorar tráfico
            x1, y1, x2, y2 = map(int, det[:4])
            y1 = int(y1 * 0.75)
            y2 = int(y2 * 0.75)
            detections.append((x1, y1, x2, y2, conf, class_id))

    filtered = non_max_suppression(np.array(detections), MAX_IOU)

    for det in filtered:
        class_id = int(det[5])
        x1, y1, x2, y2 = map(int, det[:4])
        conf = det[4]
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        label = class_names.get(class_id, f"Unknown{class_id}")
        conf_percent = f"{int(conf * 100)}%"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f'{label} {conf_percent}', (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)

        if class_id == 0:
            centers["vehicle"] = (cx, cy)
        elif class_id in [1, 2]:
            centers["obstacles"].append((cx, cy, x1, y1, x2, y2))

    return frame, centers

while True:
    ret, frame = cap.read()
    start_time = time.time()
    if not ret:
        break

    resized = cv2.resize(frame, (width, height))
    input_image = np.expand_dims(resized.transpose(2, 0, 1), axis=0).astype(np.float32) / 255.0
    results = compiled_model(input_image)
    frame, centers = process_results(results[output_layer], frame)

    # Dibujar destino
    cv2.rectangle(frame, (goal_box[0], goal_box[1]), (goal_box[2], goal_box[3]), (0, 0, 255), 2)
    cv2.putText(frame, "GOAL", (goal_box[0], goal_box[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Dibujar línea de trayectoria si hay vehículo
    if centers["vehicle"] is not None:
        goal_center = ((goal_box[0] + goal_box[2]) // 2, (goal_box[1] + goal_box[3]) // 2)
        cv2.line(frame, centers["vehicle"], goal_center, (255, 255, 0), 2)

    end_time = time.time()
    fps = 1.0 / (end_time - start_time)
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Trajectory Planning", frame)
    if cv2.waitKey(1) & 0xFF == ord("0"):
        break

cap.release()
cv2.destroyAllWindows()
