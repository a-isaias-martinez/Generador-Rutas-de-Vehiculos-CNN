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
    3: "trafficlight"  #0 se descarta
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
            centers["vehicle"] = (cx, cy, x1, y1, x2, y2)
        elif class_id in [1, 2]:
            centers["obstacles"].append((cx, cy, x1, y1, x2, y2))

    return frame, centers

def check_trajectory_collision(vehicle_box, goal_box, obstacles):
    """
    Verifica si la trayectoria entre el centro del vehículo y el centro del destino
    colisiona con algún obstáculo.

    vehicle_box: tuple (x1, y1, x2, y2)
    goal_box: tuple (x1, y1, x2, y2)
    obstacles: list of tuples (x1, y1, x2, y2)

    Returns:
        blocked (bool): True si hay colisión
        intersecting_obstacles (list): lista de obstáculos con colisión
    """
    def get_center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def lines_intersect(a1, a2, b1, b2):
        def ccw(p1, p2, p3):
            return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])
        return (ccw(a1, b1, b2) != ccw(a2, b1, b2)) and (ccw(a1, a2, b1) != ccw(a1, a2, b2))

    blocked = False
    intersecting = []

    start = get_center(vehicle_box)
    end = get_center(goal_box)

    for obs in obstacles:
        x1, y1, x2, y2 = obs
        sides = [
            ((x1, y1), (x2, y1)),  # top
            ((x2, y1), (x2, y2)),  # right
            ((x2, y2), (x1, y2)),  # bottom
            ((x1, y2), (x1, y1))   # left
        ]
        for s1, s2 in sides:
            if lines_intersect(start, end, s1, s2):
                blocked = True
                intersecting.append(obs)
                break  # basta un lado

    return blocked, intersecting



def plan_trajectory(vehicle_box, destination_box, obstacle_boxes, frame_shape):
    def box_center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def intersects_obstacle(p1, p2, obstacle_boxes):
        for obs in obstacle_boxes:
            x1, y1, x2, y2 = obs
            rect = (x1, y1, x2 - x1, y2 - y1)  # Convertir a (x, y, w, h)
            if cv2.clipLine(rect, p1, p2)[0]:
                return True
        return False

    trajectory = []
    vehicle_center = box_center(vehicle_box)
    destination_center = box_center(destination_box)

    direct_path_clear = not intersects_obstacle(vehicle_center, destination_center, obstacle_boxes)

    if direct_path_clear:
        trajectory = [vehicle_center, destination_center]
    else:
        # Intentar desvío simple lateral
        offset = 250  # píxeles de desviación lateral
        directions = [(-offset, 0), (offset, 0)]  # izquierda, derecha
        found_path = False

        for dx, dy in directions:
            mid_point = (vehicle_center[0] + dx, vehicle_center[1] + dy)

            # Verifica si los 2 segmentos están libres
            if not intersects_obstacle(vehicle_center, mid_point, obstacle_boxes) and \
               not intersects_obstacle(mid_point, destination_center, obstacle_boxes):
                trajectory = [vehicle_center, mid_point, destination_center]
                found_path = True
                break

        if not found_path:
            # Como fallback, solo devuelve los extremos
            trajectory = [vehicle_center, destination_center]

    return trajectory

def draw_trajectory(frame, trajectory):
    for i in range(len(trajectory) - 1):
        cv2.line(frame, trajectory[i], trajectory[i+1], (0, 255, 0), 2)  # verde
    for pt in trajectory:
        cv2.circle(frame, pt, 4, (0, 0, 255), -1)

def plan_trajectory_smooth_multi(vehicle_box, goal_box, obstacle_boxes, frame_shape, blocked, num_points=20):
    import numpy as np
    def get_center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def bezier_curve(P0, P1, P2, P3, num_points):
        t = np.linspace(0, 1, num_points)
        curve = (1 - t)[:, None] ** 3 * P0 + \
                3 * (1 - t)[:, None] ** 2 * t[:, None] * P1 + \
                3 * (1 - t)[:, None] * t[:, None] ** 2 * P2 + \
                t[:, None] ** 3 * P3
        return [tuple(map(int, pt)) for pt in curve]

    def is_curve_clear(curve_points, obstacles):
        for pt in curve_points:
            for obs in obstacles:
                x1, y1, x2, y2 = obs
                if x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2:
                    return False
        return True

    P0 = np.array(get_center(vehicle_box))
    P3 = np.array(get_center(goal_box))

    if not blocked:
        return [tuple(P0), tuple(P3)]

    direction = P3 - P0
    norm = np.linalg.norm(direction)
    if norm == 0:
        return [tuple(P0), tuple(P3)]
    direction = direction / norm
    perp = np.array([-direction[1], direction[0]])

    for scale in [0.3, -0.3, 0.5, -0.5, 0.7, -0.7]:  # diferentes grados de desvío
        dist = norm * abs(scale)
        offset = perp * dist

        P1 = P0 + direction * (norm * 0.25) + offset
        P2 = P3 - direction * (norm * 0.25) + offset

        # Validar puntos dentro del frame
        if not all(0 <= pt[0] < frame_shape[1] and 0 <= pt[1] < frame_shape[0] for pt in [P1, P2]):
            continue

        curve = bezier_curve(P0, P1, P2, P3, num_points)

        if is_curve_clear(curve, obstacle_boxes):
            return curve

    print("[WARNING] No se pudo encontrar una curva libre. Usando línea recta.")
    return [tuple(P0), tuple(P3)]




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
        cv2.line(frame, centers["vehicle"][0:2], goal_center, (255, 255, 0), 2)
        
        _, _, vx1, vy1, vx2, vy2 = centers["vehicle"]
        vehicle_box = (vx1, vy1, vx2, vy2)

        # Formatear lista de obstáculos como bounding boxes
        obstacle_boxes = [(ox1, oy1, ox2, oy2) for _, _, ox1, oy1, ox2, oy2 in centers["obstacles"]]


        blocked, intersecting = check_trajectory_collision(vehicle_box, goal_box, obstacle_boxes)
        trajectory = plan_trajectory_smooth_multi(vehicle_box, goal_box, obstacle_boxes, frame.shape, blocked)

                # Dibuja curva
        for i in range(len(trajectory) - 1):
            cv2.line(frame, trajectory[i], trajectory[i + 1], (0, 255, 255), 2)

        # Dibuja puntos de la curva
        for pt in trajectory:
            cv2.circle(frame, pt, 2, (0, 0, 255), -1)


        if blocked:
            cv2.putText(frame, "COLISION EN TRAJECTORIA", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
            # Opcional: resaltar obstáculos intersectados
            for obs in intersecting:
                cv2.rectangle(frame, (obs[0], obs[1]), (obs[2], obs[3]), (0, 0, 255), 2)

        
        else:
            cv2.putText(frame, "TRAJECTORIA LIBRE", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 3)
        

    end_time = time.time()
    fps = 1.0 / (end_time - start_time)
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Trajectory Planning", frame)
    if cv2.waitKey(1) & 0xFF == ord("0"):
        break

cap.release()
cv2.destroyAllWindows()
