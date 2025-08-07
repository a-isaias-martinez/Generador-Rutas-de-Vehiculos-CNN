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

def check_trajectory_collision(vehicle_box, goal_box, obstacles, safety_margin=10):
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
              #  break  # basta un lado

    return blocked, intersecting

def draw_trajectory(frame, trajectory):
    for i in range(len(trajectory) - 1):
        cv2.line(frame, trajectory[i], trajectory[i+1], (0, 255, 0), 2)  # verde
    for pt in trajectory:
        cv2.circle(frame, pt, 4, (0, 0, 255), -1)

import heapq

def astar(grid, start, goal):
    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    rows, cols = grid.shape
    open_set = [(0 + heuristic(start, goal), 0, start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current_cost, current = heapq.heappop(open_set)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols and grid[neighbor] == 0:
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    heapq.heappush(open_set, (tentative_g + heuristic(neighbor, goal), tentative_g, neighbor))
    return []

def generate_occupancy_grid(frame_shape, obstacles, cell_size=10,safety_margin = 25):
    rows = frame_shape[0] // cell_size
    cols = frame_shape[1] // cell_size
    grid = np.zeros((rows, cols), dtype=np.uint8)

    for x1, y1, x2, y2 in obstacles:

        x1 -= safety_margin
        y1 -= safety_margin
        x2 += safety_margin
        y2 += safety_margin

        grid_y1 = max(0, y1 // cell_size)
        grid_y2 = min(rows, y2 // cell_size)
        grid_x1 = max(0, x1 // cell_size)
        grid_x2 = min(cols, x2 // cell_size)
        grid[grid_y1:grid_y2+1, grid_x1:grid_x2+1] = 1  # marca como ocupado

    return grid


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
        vehicle_box = centers["vehicle"][2:6]
        obstacle_boxes = [(ox1, oy1, ox2, oy2) for _, _, ox1, oy1, ox2, oy2 in centers["obstacles"]]
        vehicle_center = centers["vehicle"][:2]
        blocked, intersecting = check_trajectory_collision(vehicle_box, goal_box, obstacle_boxes)
        cell_size = 30
        grid = generate_occupancy_grid(frame.shape, obstacle_boxes,cell_size,30)

        start = (centers["vehicle"][1] // cell_size, centers["vehicle"][0] // cell_size)
        goal = (goal_center[1] // cell_size, goal_center[0] // cell_size)

        path = astar(grid, start, goal)

        if blocked:
            for obs in intersecting:
                cv2.rectangle(frame, (obs[0], obs[1]), (obs[2], obs[3]), (0, 0, 255), 2)
            grid = generate_occupancy_grid(frame.shape, obstacle_boxes)
            cell_size = 10

            start = (centers["vehicle"][1] // cell_size, centers["vehicle"][0] // cell_size)
            goal = (goal_center[1] // cell_size, goal_center[0] // cell_size)

            path = astar(grid, start, goal)

            if path:
                # Convertir coordenadas de celdas a pixeles para seguir usando trajectory
                trajectory = [(x * cell_size + cell_size // 2, y * cell_size + cell_size // 2) for y, x in path]
            else:
                trajectory = [vehicle_center, goal_center]  # fallback si A* falla
        
        else:
            trajectory = [vehicle_center, goal_center]  # fallback si A* falla

        draw_trajectory(frame, trajectory)

    end_time = time.time()
    fps = 1.0 / (end_time - start_time)
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Trajectory Planning", frame)
    if cv2.waitKey(1) & 0xFF == ord("0"):
        break

cap.release()
cv2.destroyAllWindows()
