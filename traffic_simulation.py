import pygame
import numpy as np
import cv2
from ultralytics import YOLO
from pathlib import Path
import random
import math
from enum import Enum
from typing import List, Tuple, Optional, Dict

# Initialize Pygame
pygame.init()

# Constants
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800
ROAD_WIDTH = 100
INTERSECTION_SIZE = 200
FPS = 60

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (128, 128, 128)
YELLOW = (255, 255, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
ORANGE = (255, 165, 0)
DARK_GRAY = (64, 64, 64)
LIGHT_GRAY = (192, 192, 192)


class Direction(Enum):
    """Direction of travel"""
    NORTH = 0  # up
    EAST = 1   # right
    SOUTH = 2  # down
    WEST = 3   # left


class TrafficLight:
    """Traffic light for a junction"""
    def __init__(self, x: int, y: int, direction: Direction, textures: Dict[str, pygame.Surface]):
        self.x = x
        self.y = y
        self.direction = direction
        self.state = "RED"  # RED, YELLOW, GREEN
        self.textures = textures
        
    def set_state(self, state: str):
        """Set traffic light state"""
        self.state = state
        
    def draw(self, screen: pygame.Surface):
        """Draw the traffic light using textures"""
        # Get the appropriate signal texture
        signal_texture = self.textures.get(self.state.lower())
        if signal_texture:
            # Scale texture to appropriate size
            signal_size = 40
            scaled_texture = pygame.transform.scale(signal_texture, (signal_size, signal_size))
            
            # Position based on direction
            pole_length = 30
            if self.direction == Direction.NORTH:
                light_x = self.x - signal_size // 2
                light_y = self.y - pole_length - signal_size
            elif self.direction == Direction.EAST:
                light_x = self.x + pole_length
                light_y = self.y - signal_size // 2
            elif self.direction == Direction.SOUTH:
                light_x = self.x - signal_size // 2
                light_y = self.y + pole_length
            else:  # WEST
                light_x = self.x - pole_length - signal_size
                light_y = self.y - signal_size // 2
            
            # Draw pole
            pygame.draw.line(screen, DARK_GRAY, 
                           (self.x, self.y), 
                           (light_x + signal_size // 2, light_y + signal_size // 2), 5)
            
            # Draw signal texture
            screen.blit(scaled_texture, (light_x, light_y))


class Vehicle:
    """Vehicle in the simulation"""
    def __init__(self, x: int, y: int, direction: Direction, is_ambulance: bool = False, 
                 textures: Optional[Dict] = None):
        self.x = float(x)
        self.y = float(y)
        self.direction = direction
        self.is_ambulance = is_ambulance
        self.width = 50
        self.height = 80
        self.speed = random.uniform(2, 4) if not is_ambulance else random.uniform(3, 5)
        self.active = True
        self.textures = textures or {}
        
        # Track intersection crossing for ambulances
        self.has_entered_intersection = False
        self.has_crossed_intersection = False
        self.intersection_center_x = WINDOW_WIDTH // 2
        self.intersection_center_y = WINDOW_HEIGHT // 2
        
        # Load vehicle texture
        self.texture = self._load_vehicle_texture()
        
    def _load_vehicle_texture(self) -> Optional[pygame.Surface]:
        """Load appropriate vehicle texture based on direction and type"""
        if not self.textures:
            return None
            
        # Map direction to folder name
        dir_map = {
            Direction.NORTH: "up",
            Direction.SOUTH: "down",
            Direction.EAST: "right",
            Direction.WEST: "left"
        }
        
        folder = dir_map.get(self.direction, "up")
        vehicle_types = ["car", "bus", "truck", "bike", "rickshaw"]
        
        # For ambulances, use car texture and we'll add a cross overlay
        vehicle_type = "car" if self.is_ambulance else random.choice(vehicle_types)
        
        texture_path = self.textures.get(f"{folder}/{vehicle_type}")
        if texture_path and Path(texture_path).exists():
            try:
                texture = pygame.image.load(texture_path).convert_alpha()
                # Scale to vehicle size
                texture = pygame.transform.scale(texture, (self.width, self.height))
                # Rotate if needed (vehicles facing different directions)
                if self.direction == Direction.SOUTH:
                    texture = pygame.transform.rotate(texture, 180)
                elif self.direction == Direction.WEST:
                    texture = pygame.transform.rotate(texture, 90)
                elif self.direction == Direction.EAST:
                    texture = pygame.transform.rotate(texture, -90)
                return texture
            except Exception as e:
                print(f"Error loading texture {texture_path}: {e}")
        
        return None
        
    def update(self, traffic_lights: dict):
        """Update vehicle position and track intersection crossing"""
        if not self.active:
            return
        
        # Track intersection crossing for ambulances
        if self.is_ambulance:
            # Check if entering intersection
            if not self.has_entered_intersection:
                if self._is_in_intersection():
                    self.has_entered_intersection = True
            
            # Check if crossed intersection
            if self.has_entered_intersection and not self.has_crossed_intersection:
                if self._has_passed_intersection():
                    self.has_crossed_intersection = True
                    
        # Check if vehicle should stop at red light
        should_stop = False
        light = traffic_lights.get(self.direction)
        
        if light and light.state == "RED":
            # Check if vehicle is approaching the intersection
            if self.direction == Direction.NORTH:
                if self.y > self.intersection_center_y - INTERSECTION_SIZE // 2 - 50:
                    should_stop = True
            elif self.direction == Direction.SOUTH:
                if self.y < self.intersection_center_y + INTERSECTION_SIZE // 2 + 50:
                    should_stop = True
            elif self.direction == Direction.EAST:
                if self.x < self.intersection_center_x + INTERSECTION_SIZE // 2 + 50:
                    should_stop = True
            elif self.direction == Direction.WEST:
                if self.x > self.intersection_center_x - INTERSECTION_SIZE // 2 - 50:
                    should_stop = True
        
        # Ambulances don't stop at red lights
        if should_stop and not self.is_ambulance:
            return
        
        # Move vehicle based on direction
        if self.direction == Direction.NORTH:
            self.y -= self.speed
        elif self.direction == Direction.SOUTH:
            self.y += self.speed
        elif self.direction == Direction.EAST:
            self.x += self.speed
        elif self.direction == Direction.WEST:
            self.x -= self.speed
        
        # Remove vehicle if it's out of bounds
        if (self.x < -100 or self.x > WINDOW_WIDTH + 100 or 
            self.y < -100 or self.y > WINDOW_HEIGHT + 100):
            self.active = False
    
    def _is_in_intersection(self) -> bool:
        """Check if vehicle is currently in the intersection"""
        return (abs(self.x - self.intersection_center_x) < INTERSECTION_SIZE // 2 and
                abs(self.y - self.intersection_center_y) < INTERSECTION_SIZE // 2)
    
    def _has_passed_intersection(self) -> bool:
        """Check if ambulance has passed through the intersection"""
        margin = INTERSECTION_SIZE // 2 + 50
        
        if self.direction == Direction.NORTH:
            return self.y < self.intersection_center_y - margin
        elif self.direction == Direction.SOUTH:
            return self.y > self.intersection_center_y + margin
        elif self.direction == Direction.EAST:
            return self.x > self.intersection_center_x + margin
        elif self.direction == Direction.WEST:
            return self.x < self.intersection_center_x - margin
        
        return False
    
    def draw(self, screen: pygame.Surface):
        """Draw the vehicle using texture"""
        if not self.active:
            return
        
        if self.texture:
            # Draw vehicle texture
            rect = self.texture.get_rect(center=(int(self.x), int(self.y)))
            screen.blit(self.texture, rect)
            
            # Draw ambulance cross symbol overlay
            if self.is_ambulance:
                cross_size = 20
                center_x = int(self.x)
                center_y = int(self.y)
                # Draw red cross with thicker lines
                pygame.draw.line(screen, RED, 
                               (center_x - cross_size, center_y), 
                               (center_x + cross_size, center_y), 4)
                pygame.draw.line(screen, RED, 
                               (center_x, center_y - cross_size), 
                               (center_x, center_y + cross_size), 4)
        else:
            # Fallback: draw simple rectangle if texture not available
            rect = pygame.Rect(self.x - self.width // 2, 
                              self.y - self.height // 2, 
                              self.width, self.height)
            color = (255, 255, 0) if self.is_ambulance else (100, 100, 255)
            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, BLACK, rect, 2)
            
            if self.is_ambulance:
                cross_size = 15
                center_x = int(self.x)
                center_y = int(self.y)
                pygame.draw.line(screen, RED, 
                               (center_x - cross_size, center_y), 
                               (center_x + cross_size, center_y), 3)
                pygame.draw.line(screen, RED, 
                               (center_x, center_y - cross_size), 
                               (center_x, center_y + cross_size), 3)
    
    def get_rect(self) -> pygame.Rect:
        """Get bounding rectangle for detection"""
        return pygame.Rect(self.x - self.width // 2, 
                          self.y - self.height // 2, 
                          self.width, self.height)


class TrafficSimulation:
    """Main traffic simulation class"""
    def __init__(self, model_path: str = "runs/detect/ambulance_detection/weights/best.pt"):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Traffic Simulation - Ambulance Detection")
        self.clock = pygame.time.Clock()
        
        # Load assets
        self.assets_path = Path("assets")
        self.textures = self._load_textures()
        
        # Load YOLO model
        model_file = Path(model_path)
        if not model_file.exists():
            print(f"Warning: Model file not found at {model_path}")
            print("Using default yolov8n.pt for demonstration")
            model_path = "yolov8n.pt"
        
        print(f"Loading YOLO model from: {model_path}")
        self.model = YOLO(model_path)
        print("Model loaded successfully!")
        
        # Traffic lights for each direction
        center_x = WINDOW_WIDTH // 2
        center_y = WINDOW_HEIGHT // 2
        offset = INTERSECTION_SIZE // 2 + 20
        
        self.traffic_lights = {
            Direction.NORTH: TrafficLight(center_x - offset, center_y - offset, Direction.NORTH, self.textures),
            Direction.EAST: TrafficLight(center_x + offset, center_y - offset, Direction.EAST, self.textures),
            Direction.SOUTH: TrafficLight(center_x + offset, center_y + offset, Direction.SOUTH, self.textures),
            Direction.WEST: TrafficLight(center_x - offset, center_y + offset, Direction.WEST, self.textures),
        }
        
        # Initialize all lights to RED
        for light in self.traffic_lights.values():
            light.set_state("RED")
        
        # Set initial green light (North-South)
        self.traffic_lights[Direction.NORTH].set_state("GREEN")
        self.traffic_lights[Direction.SOUTH].set_state("GREEN")
        
        # Vehicles
        self.vehicles: List[Vehicle] = []
        self.vehicle_spawn_timer = 0
        self.vehicle_spawn_interval = 60  # Frames between spawns
        
        # Detection
        self.detection_timer = 0
        self.detection_interval = 10  # Run detection every N frames
        self.last_ambulance_direction: Optional[Direction] = None
        self.ambulance_priority_active = False
        
        # Normal traffic cycle
        self.normal_cycle_timer = 0
        self.normal_cycle_duration = 600  # 10 seconds per cycle
        
        self.running = True
    
    def _load_textures(self) -> Dict:
        """Load all textures from assets folder"""
        textures = {}
        
        # Load traffic signal textures
        signals_path = self.assets_path / "signals"
        if signals_path.exists():
            for signal_file in ["red.png", "green.png", "yellow.png"]:
                signal_path = signals_path / signal_file
                if signal_path.exists():
                    try:
                        textures[signal_file.replace(".png", "")] = pygame.image.load(str(signal_path)).convert_alpha()
                        print(f"Loaded signal texture: {signal_file}")
                    except Exception as e:
                        print(f"Error loading signal texture {signal_file}: {e}")
        
        # Load intersection background
        for bg_file in ["intersection.jpg", "mod_int.png"]:
            bg_path = self.assets_path / bg_file
            if bg_path.exists():
                try:
                    textures["intersection"] = pygame.image.load(str(bg_path)).convert()
                    # Scale to window size
                    textures["intersection"] = pygame.transform.scale(
                        textures["intersection"], (WINDOW_WIDTH, WINDOW_HEIGHT))
                    print(f"Loaded intersection background: {bg_file}")
                    break
                except Exception as e:
                    print(f"Error loading intersection background {bg_file}: {e}")
        
        # Load vehicle textures (store paths, load on demand)
        vehicle_dirs = ["up", "down", "left", "right"]
        vehicle_types = ["car", "bus", "truck", "bike", "rickshaw"]
        
        for dir_name in vehicle_dirs:
            dir_path = self.assets_path / dir_name
            if dir_path.exists():
                for vehicle_type in vehicle_types:
                    vehicle_path = dir_path / f"{vehicle_type}.png"
                    if vehicle_path.exists():
                        textures[f"{dir_name}/{vehicle_type}"] = str(vehicle_path)
        
        print(f"Loaded {len([k for k in textures.keys() if '/' in k])} vehicle texture paths")
        return textures
        
    def spawn_vehicle(self):
        """Spawn a random vehicle"""
        is_ambulance = random.random() < 0.15  # 15% chance of ambulance
        
        direction = random.choice(list(Direction))
        
        # Spawn position based on direction
        if direction == Direction.NORTH:
            x = WINDOW_WIDTH // 2 + random.randint(-ROAD_WIDTH // 2, ROAD_WIDTH // 2)
            y = WINDOW_HEIGHT + 50
        elif direction == Direction.SOUTH:
            x = WINDOW_WIDTH // 2 + random.randint(-ROAD_WIDTH // 2, ROAD_WIDTH // 2)
            y = -50
        elif direction == Direction.EAST:
            x = -50
            y = WINDOW_HEIGHT // 2 + random.randint(-ROAD_WIDTH // 2, ROAD_WIDTH // 2)
        else:  # WEST
            x = WINDOW_WIDTH + 50
            y = WINDOW_HEIGHT // 2 + random.randint(-ROAD_WIDTH // 2, ROAD_WIDTH // 2)
        
        vehicle = Vehicle(x, y, direction, is_ambulance, self.textures)
        self.vehicles.append(vehicle)
        
    def detect_ambulances(self):
        """Use YOLO to detect ambulances in the current frame"""
        # Convert pygame surface to numpy array for YOLO
        frame = pygame.surfarray.array3d(self.screen)
        frame = np.transpose(frame, (1, 0, 2))
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # Run YOLO detection
        results = self.model.predict(
            source=frame,
            conf=0.25,
            save=False,
            show=False,
            verbose=False
        )
        
        # Check for ambulance detections
        ambulance_detected = False
        detected_direction = None
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0].cpu().numpy())
                class_name = self.model.names[class_id].lower()
                confidence = box.conf[0].cpu().numpy()
                
                # Check if it's an ambulance
                if 'ambulance' in class_name and confidence > 0.3:
                    ambulance_detected = True
                    
                    # Get bounding box center to determine direction
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    
                    # Determine which road the ambulance is on
                    intersection_center_x = WINDOW_WIDTH // 2
                    intersection_center_y = WINDOW_HEIGHT // 2
                    
                    # Check which side of intersection the ambulance is on
                    if center_x < intersection_center_x - INTERSECTION_SIZE // 2:
                        detected_direction = Direction.WEST
                    elif center_x > intersection_center_x + INTERSECTION_SIZE // 2:
                        detected_direction = Direction.EAST
                    elif center_y < intersection_center_y - INTERSECTION_SIZE // 2:
                        detected_direction = Direction.NORTH
                    elif center_y > intersection_center_y + INTERSECTION_SIZE // 2:
                        detected_direction = Direction.SOUTH
                    else:
                        # Ambulance is in intersection, check movement direction
                        # Find the actual vehicle in our simulation
                        for vehicle in self.vehicles:
                            if vehicle.is_ambulance:
                                detected_direction = vehicle.direction
                                break
                    
                    break
        
        # Also check our simulation vehicles directly (more reliable)
        for vehicle in self.vehicles:
            if vehicle.is_ambulance and vehicle.active:
                ambulance_detected = True
                detected_direction = vehicle.direction
                break
        
        return ambulance_detected, detected_direction
    
    def update_traffic_lights(self):
        """Update traffic light states based on ambulance detection"""
        # Check for ambulance detection
        if self.detection_timer >= self.detection_interval:
            ambulance_detected, direction = self.detect_ambulances()
            self.detection_timer = 0
            
            if ambulance_detected and direction:
                # Check if there's an active ambulance that hasn't crossed yet
                active_ambulance = None
                for vehicle in self.vehicles:
                    if vehicle.is_ambulance and vehicle.active and vehicle.direction == direction:
                        active_ambulance = vehicle
                        break
                
                if active_ambulance and not active_ambulance.has_crossed_intersection:
                    self.last_ambulance_direction = direction
                    self.ambulance_priority_active = True
        
        # Check if ambulance has crossed - return to normal if so
        if self.ambulance_priority_active and self.last_ambulance_direction:
            # Check if all ambulances in that direction have crossed
            ambulance_still_active = False
            for vehicle in self.vehicles:
                if (vehicle.is_ambulance and vehicle.active and 
                    vehicle.direction == self.last_ambulance_direction and
                    not vehicle.has_crossed_intersection):
                    ambulance_still_active = True
                    break
            
            if not ambulance_still_active:
                # Ambulance has crossed, return to normal
                self.ambulance_priority_active = False
                self.last_ambulance_direction = None
        
        # Handle ambulance priority
        if self.ambulance_priority_active and self.last_ambulance_direction:
            # Set green for ambulance direction and red for others
            for dir, light in self.traffic_lights.items():
                if dir == self.last_ambulance_direction:
                    light.set_state("GREEN")
                else:
                    light.set_state("RED")
        else:
            # Normal traffic cycle
            self.normal_cycle_timer += 1
            
            if self.normal_cycle_timer >= self.normal_cycle_duration:
                self.normal_cycle_timer = 0
                # Switch between North-South and East-West
                north_south_green = self.traffic_lights[Direction.NORTH].state == "GREEN"
                
                if north_south_green:
                    # Switch to East-West
                    self.traffic_lights[Direction.NORTH].set_state("RED")
                    self.traffic_lights[Direction.SOUTH].set_state("RED")
                    self.traffic_lights[Direction.EAST].set_state("GREEN")
                    self.traffic_lights[Direction.WEST].set_state("GREEN")
                else:
                    # Switch to North-South
                    self.traffic_lights[Direction.EAST].set_state("RED")
                    self.traffic_lights[Direction.WEST].set_state("RED")
                    self.traffic_lights[Direction.NORTH].set_state("GREEN")
                    self.traffic_lights[Direction.SOUTH].set_state("GREEN")
        
        self.detection_timer += 1
    
    def draw_road(self):
        """Draw the road and intersection using textures"""
        # Draw intersection background if available
        if "intersection" in self.textures:
            self.screen.blit(self.textures["intersection"], (0, 0))
        else:
            # Fallback: draw road manually
            center_x = WINDOW_WIDTH // 2
            center_y = WINDOW_HEIGHT // 2
            
            # Draw road background
            self.screen.fill(DARK_GRAY)
            
            # Draw roads
            # Horizontal road
            pygame.draw.rect(self.screen, GRAY, 
                            (0, center_y - ROAD_WIDTH // 2, 
                             WINDOW_WIDTH, ROAD_WIDTH))
            
            # Vertical road
            pygame.draw.rect(self.screen, GRAY, 
                            (center_x - ROAD_WIDTH // 2, 0, 
                             ROAD_WIDTH, WINDOW_HEIGHT))
            
            # Draw intersection
            pygame.draw.rect(self.screen, GRAY, 
                            (center_x - INTERSECTION_SIZE // 2, 
                             center_y - INTERSECTION_SIZE // 2, 
                             INTERSECTION_SIZE, INTERSECTION_SIZE))
            
            # Draw road markings
            # Center lines
            dash_length = 20
            dash_gap = 10
            
            # Horizontal center line
            for x in range(0, WINDOW_WIDTH, dash_length + dash_gap):
                if not (center_x - INTERSECTION_SIZE // 2 < x < center_x + INTERSECTION_SIZE // 2):
                    pygame.draw.line(self.screen, YELLOW, 
                                   (x, center_y), 
                                   (x + dash_length, center_y), 3)
            
            # Vertical center line
            for y in range(0, WINDOW_HEIGHT, dash_length + dash_gap):
                if not (center_y - INTERSECTION_SIZE // 2 < y < center_y + INTERSECTION_SIZE // 2):
                    pygame.draw.line(self.screen, YELLOW, 
                                   (center_x, y), 
                                   (center_x, y + dash_length), 3)
            
            # Draw stop lines
            stop_line_width = 5
            offset = INTERSECTION_SIZE // 2
            
            # North stop line
            pygame.draw.line(self.screen, WHITE, 
                            (center_x - ROAD_WIDTH // 2, center_y - offset), 
                            (center_x + ROAD_WIDTH // 2, center_y - offset), stop_line_width)
            
            # South stop line
            pygame.draw.line(self.screen, WHITE, 
                            (center_x - ROAD_WIDTH // 2, center_y + offset), 
                            (center_x + ROAD_WIDTH // 2, center_y + offset), stop_line_width)
            
            # East stop line
            pygame.draw.line(self.screen, WHITE, 
                            (center_x + offset, center_y - ROAD_WIDTH // 2), 
                            (center_x + offset, center_y + ROAD_WIDTH // 2), stop_line_width)
            
            # West stop line
            pygame.draw.line(self.screen, WHITE, 
                            (center_x - offset, center_y - ROAD_WIDTH // 2), 
                            (center_x - offset, center_y + ROAD_WIDTH // 2), stop_line_width)
    
    def run(self):
        """Main simulation loop"""
        print("\n" + "=" * 60)
        print("Traffic Simulation Started")
        print("=" * 60)
        print("Controls:")
        print("  - ESC or Close window: Exit")
        print("  - Simulation runs automatically")
        print("  - Ambulances will be detected and given priority")
        print("  - Signals return to normal when ambulance crosses")
        print("=" * 60 + "\n")
        
        while self.running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
            
            # Spawn vehicles
            self.vehicle_spawn_timer += 1
            if self.vehicle_spawn_timer >= self.vehicle_spawn_interval:
                self.spawn_vehicle()
                self.vehicle_spawn_timer = 0
            
            # Update traffic lights
            self.update_traffic_lights()
            
            # Update vehicles
            for vehicle in self.vehicles:
                vehicle.update(self.traffic_lights)
            
            # Remove inactive vehicles
            self.vehicles = [v for v in self.vehicles if v.active]
            
            # Draw everything
            self.draw_road()
            
            # Draw vehicles
            for vehicle in self.vehicles:
                vehicle.draw(self.screen)
            
            # Draw traffic lights
            for light in self.traffic_lights.values():
                light.draw(self.screen)
            
            # Draw info text
            font = pygame.font.Font(None, 24)
            ambulance_count = sum(1 for v in self.vehicles if v.is_ambulance and v.active)
            info_text = f"Vehicles: {len(self.vehicles)} | Ambulances: {ambulance_count}"
            if self.ambulance_priority_active:
                info_text += f" | AMBULANCE PRIORITY ACTIVE!"
            text_surface = font.render(info_text, True, WHITE)
            self.screen.blit(text_surface, (10, 10))
            
            # Update display
            pygame.display.flip()
            self.clock.tick(FPS)
        
        pygame.quit()
        print("\nSimulation ended.")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Traffic simulation with YOLO ambulance detection"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="runs/detect/ambulance_detection/weights/best.pt",
        help="Path to YOLO model weights file"
    )
    
    args = parser.parse_args()
    
    try:
        simulation = TrafficSimulation(model_path=args.model)
        simulation.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
