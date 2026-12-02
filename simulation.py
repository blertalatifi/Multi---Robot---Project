# CELL 143 - ONE-CELL RECOVERY / RIKTHIMI I MJEDISIT
# Ky hap rikthen definicionet e kodit origjinal pa ritrajnuar modelet.
# Kujdes: DQN inicializohet me pesha te reja; pesha e trajnuar nuk rikthehet automatikisht.
import numpy as np
import heapq
import random
import copy
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

warehouse = np.zeros((10,10),dtype=int)
warehouse[2:5,2]=1
warehouse[2:5,5]=1
warehouse[6:9,7]=1
robots = {"Robot 1":(0,0),"Robot 2":(0,9),"Robot 3":(9,0)}
tasks = [
 {"id":"Task 1","pickup":(1,1),"delivery":(9,8),"priority":3},
 {"id":"Task 2","pickup":(1,8),"delivery":(8,5),"priority":2},
 {"id":"Task 3","pickup":(8,1),"delivery":(1,6),"priority":1},
]
# Perdorim caktimin origjinal te tri detyrave

# Nga qeliza origjinale 4
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# Nga qeliza origjinale 4
def astar(grid, start, goal):
    rows, cols = grid.shape

    open_set = [(heuristic(start, goal), 0, start)]
    came_from = {}
    best_cost = {start: 0}

    directions = [
        (0, 1), (0, -1),
        (1, 0), (-1, 0)
    ]

    while open_set:
        _, cost, current = heapq.heappop(open_set)

        if cost > best_cost[current]:
            continue

        if current == goal:
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            return path[::-1]

        for dy, dx in directions:
            neighbor = (
                current[0] + dy,
                current[1] + dx
            )

            y, x = neighbor

            if not (0 <= y < rows and 0 <= x < cols):
                continue

            if grid[y, x] == 1:
                continue

            new_cost = cost + 1

            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                came_from[neighbor] = current

                priority = new_cost + heuristic(neighbor, goal)

                heapq.heappush(
                    open_set,
                    (priority, new_cost, neighbor)
                )

    return None

# Nga qeliza origjinale 7
def space_time_astar(grid, start, goal, reserved, edges,
                     max_time=100):

    rows, cols = grid.shape

    # Gjendja permban pozicionin dhe kohen: (y, x, t)
    start_state = (start[0], start[1], 0)

    # Kontrollojme nese pozicioni fillestar eshte i zene
    if start_state in reserved:
        return None

    # Radha e prioriteteve per algoritmin A*
    queue = [(heuristic(start, goal), 0, start_state)]

    # Ruajme gjendjet paraprake per rindertimin e rruges
    parent = {}
    visited = set()

    # Levizjet: lart, poshte, majtas, djathtas dhe pritje
    moves = [(0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)]

    while queue:
        _, cost, state = heapq.heappop(queue)

        if state in visited:
            continue

        visited.add(state)

        y, x, t = state

        # Kontrollojme nese roboti ka arritur destinacionin
        # dhe nese destinacioni mbetet i lire ne te ardhmen
        if (y, x) == goal:
            if all((y, x, future) not in reserved
                   for future in range(t, max_time + 1)):

                path = [state]

                while state in parent:
                    state = parent[state]
                    path.append(state)

                # Kthejme vetem pozicionet, pa kohen
                return [(py, px) for py, px, _ in path[::-1]]

        if t >= max_time:
            continue

        # Shqyrtojme pozicionet e mundshme ne hapin tjeter
        for dy, dx in moves:
            ny, nx = y + dy, x + dx
            nt = t + 1

            # Nuk lejojme daljen jashte fabrikes
            if not (0 <= ny < rows and 0 <= nx < cols):
                continue

            # Nuk lejojme kalimin neper raftet statike
            if grid[ny, nx] == 1:
                continue

            # Nuk lejojme dy robote ne te njejten qelize
            if (ny, nx, nt) in reserved:
                continue

            # Nuk lejojme shkembimin e pozicioneve
            # mes dy roboteve ne te njejten kohe
            if ((ny, nx), (y, x), t) in edges:
                continue

            next_state = (ny, nx, nt)

            if next_state in visited:
                continue

            # Kostoja rritet per cdo levizje ose pritje
            new_cost = cost + 1

            # Prioriteti = kosto + distanca Manhattan
            priority = new_cost + heuristic((ny, nx), goal)

            if next_state not in parent:
                parent[next_state] = (y, x, t)

            heapq.heappush(
                queue, (priority, new_cost, next_state)
            )

    # Nuk u gjet rruge brenda kufirit kohor
    return None

# Nga qeliza origjinale 24
def calculate_reward(
    reached_goal=False,
    collision=False,
    moved=True,
    picked_package=False
):
    # Shperblimi fillestar per nje hap
    reward = -1

    # Nese roboti perplaset, merr denim
    if collision:
        reward -= 100

    # Nese roboti merr paketen, shperblehet
    if picked_package:
        reward += 20

    # Nese roboti arrin destinacionin
    if reached_goal:
        reward += 100

    # Nese roboti nuk leviz, merr denim te vogel
    if not moved:
        reward -= 2

    return reward

# Nga qeliza origjinale 25
def get_robot_state(name, positions, assignments,
                    carrying=False):

    # Pozicioni aktual i robotit
    robot_position = positions[name]

    # Detyra qe i eshte caktuar
    task = assignments[name]

    # Pozicioni i paketes
    pickup = task["pickup"]

    # Destinacioni i paketes
    delivery = task["delivery"]

    # Pozicionet e roboteve te tjere
    other_robots = [
        position
        for robot_name, position in positions.items()
        if robot_name != name
    ]

    # Krijojme gjendjen e robotit
    state = {
        "position": robot_position,
        "pickup": pickup,
        "delivery": delivery,
        "carrying": carrying,
        "priority": task["priority"],
        "other_robots": other_robots
    }

    return state

# Nga qeliza origjinale 26
class MultiRobotEnvironment:

    def __init__(self, warehouse, robots, assignments):

        # Ruajme harten e fabrikes
        self.warehouse = warehouse.copy()

        # Ruajme pozicionet fillestare te roboteve
        self.initial_positions = robots.copy()

        # Ruajme detyrat e secilit robot
        self.assignments = assignments

        # Veprimet e mundshme
        self.actions = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1),   # Right
            4: (0, 0)    # Wait
}

        # Inicializojme mjedisin
        self.reset()

    def reset(self):

        # Kthejme robotet ne pozicionet fillestare
        self.positions = self.initial_positions.copy()

        # Ne fillim asnje robot nuk ka pakete
        self.carrying = {
            name: False for name in self.positions
        }

        # Asnje detyre nuk eshte perfunduar
        self.completed = {
            name: False for name in self.positions
        }

        # Kthejme gjendjen e roboteve
        return self.get_states()

    def get_states(self):

        # Marrim gjendjen per secilin robot
        states = {}

        for name in self.positions:

            states[name] = get_robot_state(
                name,
                self.positions,
                self.assignments,
                self.carrying[name]
            )

        return states

    def step(self, robot_actions):

        # Ruajme pozicionet e reja
        new_positions = {}

        # Ruajme shperblimet
        rewards = {}

        # Llogarisim levizjen e secilit robot
        for name, action_id in robot_actions.items():

            y, x = self.positions[name]
            dy, dx = self.actions[action_id]

            new_y = y + dy
            new_x = x + dx

            # Kontrollojme kufijte dhe raftet
            if (
                new_y < 0 or new_y >= self.warehouse.shape[0]
                or new_x < 0 or new_x >= self.warehouse.shape[1]
                or self.warehouse[new_y, new_x] == 1
            ):

                # Nese levizja eshte e pavlefshme
                new_positions[name] = (y, x)

                rewards[name] = calculate_reward(
                    collision=True,
                    moved=False
                )

            else:

                # Nese levizja eshte e vlefshme
                new_positions[name] = (new_y, new_x)

                rewards[name] = calculate_reward(
                    moved=(action_id != 4)
                )

        # Kontrollojme marrjen dhe dorezimin e paketave
        for name in new_positions:

            task = self.assignments[name]
            position = new_positions[name]

            # Kontrollojme marrjen e paketes
            if (
                position == task["pickup"]
                and not self.carrying[name]
            ):

                self.carrying[name] = True
                rewards[name] += 20

            # Kontrollojme dorezimin e paketes
            if (
                position == task["delivery"]
                and self.carrying[name]
                and not self.completed[name]
            ):

                self.completed[name] = True
                rewards[name] += 100

        # Perditesojme pozicionet
        self.positions = new_positions

        # Kontrollojme nese te gjitha detyrat kane perfunduar
        done = all(self.completed.values())

        return self.get_states(), rewards, done

# Nga qeliza origjinale 27
class SafeMultiRobotEnvironment(MultiRobotEnvironment):

    def step(self, robot_actions):

        # Ruajme pozicionet aktuale
        old_positions = self.positions.copy()

        # Pozicionet qe robotet synojne
        proposed = {}

        # Shperblimet per secilin robot
        rewards = {}

        # Robotet qe tentojne levizje te pavlefshme
        blocked = set()

        # FAZA 1 - Kontrollojme muret dhe raftet
        for name in self.positions:

            # Robotet qe kane perfunduar nuk levizin
            action_id = (
                4 if self.completed[name]
                else robot_actions.get(name, 4)
            )

            y, x = old_positions[name]
            dy, dx = self.actions[action_id]

            ny, nx = y + dy, x + dx

            # Kontrollojme kufijte dhe pengesat
            invalid = (
                ny < 0 or ny >= self.warehouse.shape[0]
                or nx < 0 or nx >= self.warehouse.shape[1]
            )

            if not invalid:
                invalid = self.warehouse[ny, nx] == 1

            if invalid:
                proposed[name] = (y, x)
                blocked.add(name)
            else:
                proposed[name] = (ny, nx)

        # FAZA 2 - Zgjidhim konfliktet mes roboteve
        # Perserisim kontrollin sepse ndalimi i nje roboti
        # mund te bllokoje edhe nje robot tjeter
        changed = True

        while changed:
            changed = False
            names = list(self.positions)

            for i in range(len(names)):
                for j in range(i + 1, len(names)):

                    a, b = names[i], names[j]

                    # Dy robote ne te njejten qelize
                    same_cell = proposed[a] == proposed[b]

                    # Dy robote shkemben pozicionet
                    swap = (
                        proposed[a] == old_positions[b]
                        and proposed[b] == old_positions[a]
                        and proposed[a] != old_positions[a]
                    )

                    if same_cell or swap:
                        for name in (a, b):
                            if proposed[name] != old_positions[name]:
                                proposed[name] = old_positions[name]
                                blocked.add(name)
                                changed = True

        # FAZA 3 - Perditesojme pozicionet dhe rewards
        for name in self.positions:

            moved = proposed[name] != old_positions[name]

            rewards[name] = calculate_reward(
                collision=(name in blocked),
                moved=moved
            )

        self.positions = proposed

        # FAZA 4 - Kontrollojme paketat dhe dorezimet
        for name in self.positions:

            if self.completed[name]:
                continue

            task = self.assignments[name]
            position = self.positions[name]

            # Marrja e paketes
            if position == task["pickup"] and not self.carrying[name]:
                self.carrying[name] = True
                rewards[name] += 20

            # Dorezimi i paketes
            if position == task["delivery"] and self.carrying[name]:
                self.completed[name] = True
                rewards[name] += 100

        done = all(self.completed.values())

        return self.get_states(), rewards, done

# Nga qeliza origjinale 29
class DynamicMultiRobotEnvironment(SafeMultiRobotEnvironment):

    def __init__(self, warehouse, robots, assignments):

        # Inicializojme mjedisin ekzistues
        super().__init__(warehouse, robots, assignments)

        # Ruajme harten origjinale
        self.original_warehouse = warehouse.copy()

        # Ruajme pengesat dinamike
        self.dynamic_obstacles = set()

    def add_obstacle(self, position):

        # Marrim koordinatat e pengeses
        y, x = position

        # Kontrollojme kufijte e fabrikes
        if not (
            0 <= y < self.warehouse.shape[0]
            and 0 <= x < self.warehouse.shape[1]
        ):
            print("Invalid obstacle position!")
            return

        # Nuk vendosim pengese mbi nje raft
        if self.original_warehouse[y, x] == 1:
            print("Position already contains a shelf!")
            return

        # Nuk vendosim pengese mbi nje robot
        if position in self.positions.values():
            print("Cannot place obstacle on a robot!")
            return

        # Shtojme pengesen ne harte
        self.dynamic_obstacles.add(position)
        self.warehouse[y, x] = 1

        print(f"Dynamic obstacle added at {position}")

    def remove_obstacle(self, position):

        # Kontrollojme nese pengesa ekziston
        if position in self.dynamic_obstacles:

            # Largojme pengesen
            self.dynamic_obstacles.remove(position)

            # Rikthejme qelizen e lire
            y, x = position
            self.warehouse[y, x] = 0

            print(f"Dynamic obstacle removed from {position}")

        else:
            print("No dynamic obstacle at this position!")

# Nga qeliza origjinale 30
def dynamic_heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# Nga qeliza origjinale 30
def dynamic_astar(grid, start, goal):

    # Lista e pozicioneve qe duhet te kontrollohen
    open_list = []
    heapq.heappush(open_list, (0, start))

    # Ruajme pozicionin paraprak per secilen qelize
    came_from = {}

    # Kostoja nga fillimi deri te pozicioni aktual
    g_score = {start: 0}

    while open_list:

        _, current = heapq.heappop(open_list)

        # Nese kemi arritur ne destinacion
        if current == goal:

            # Rindertojme rrugen
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            return path[::-1]

        # Kontrollojme kater drejtimet e levizjes
        for dy, dx in [(-1, 0), (1, 0),
                       (0, -1), (0, 1)]:

            ny = current[0] + dy
            nx = current[1] + dx

            # Kontrollojme kufijte e hartes
            if not (
                0 <= ny < grid.shape[0]
                and 0 <= nx < grid.shape[1]
            ):
                continue

            # Nuk lejojme kalimin neper pengesa
            if grid[ny, nx] == 1:
                continue

            neighbor = (ny, nx)
            new_cost = g_score[current] + 1

            # Perditesojme rrugen nese gjejme
            # nje alternative me te mire
            if (
                neighbor not in g_score
                or new_cost < g_score[neighbor]
            ):

                g_score[neighbor] = new_cost

                priority = (
                    new_cost
                    + dynamic_heuristic(neighbor, goal)
                )

                heapq.heappush(
                    open_list,
                    (priority, neighbor)
                )

                came_from[neighbor] = current

    # Nese nuk ekziston rruge
    return None

# Nga qeliza origjinale 33
def encode_robot_state(state, grid_shape=(10, 10)):

    # Madhesia e fabrikes
    height, width = grid_shape

    # Pozicioni aktual i robotit
    y, x = state["position"]

    # Pozicioni i paketes
    py, px = state["pickup"]

    # Destinacioni i paketes
    dy, dx = state["delivery"]

    # Normalizojme koordinatat ne intervalin 0-1
    vector = [
        y / (height - 1),
        x / (width - 1),

        py / (height - 1),
        px / (width - 1),

        dy / (height - 1),
        dx / (width - 1),

        # 1 nese roboti ka pakete, 0 nese jo
        float(state["carrying"]),

        # Prioriteti i detyres
        state["priority"] / 3
    ]

    # Shtojme pozicionet e roboteve te tjere
    for other_y, other_x in state["other_robots"]:

        vector.append(other_y / (height - 1))
        vector.append(other_x / (width - 1))

    # Kthejme vektorin numerik
    return np.array(vector, dtype=np.float32)

# Nga qeliza origjinale 34
class MultiRobotAIEnvironment:

    def __init__(self, warehouse, robots, assignments):

        # Krijojme mjedisin me kontroll te perplasjeve
        self.env = DynamicMultiRobotEnvironment(
            warehouse,
            robots,
            assignments
        )

        # Ruajme emrat e roboteve
        self.robot_names = list(robots.keys())

        # Numri i veprimeve te mundshme
        self.action_size = 5

        # Madhesia e vektorit te gjendjes
        self.state_size = 12

    def reset(self):

        # Rikthejme robotet ne fillim
        states = self.env.reset()

        # Kthejme gjendjet ne vektore numerike
        encoded_states = {}

        for name, state in states.items():
            encoded_states[name] = encode_robot_state(state)

        return encoded_states

    def step(self, robot_actions):

        # Ekzekutojme veprimet e roboteve
        states, rewards, done = self.env.step(robot_actions)

        # Kodojme gjendjet e reja
        encoded_states = {}

        for name, state in states.items():
            encoded_states[name] = encode_robot_state(state)

        return encoded_states, rewards, done

# Nga qeliza origjinale 35
class TrainingMultiRobotEnvironment(MultiRobotAIEnvironment):

    def __init__(self, warehouse, robots, assignments,
                 max_steps=100):

        # Inicializojme mjedisin AI
        super().__init__(warehouse, robots, assignments)

        # Numri maksimal i hapave per episod
        self.max_steps = max_steps

        # Numeruesi i hapave
        self.current_step = 0

        # Tregon nese episodi ka perfunduar
        self.episode_finished = False

    def reset(self):

        # Fillojme nje episod te ri
        self.current_step = 0
        self.episode_finished = False

        # Rikthejme robotet ne pozicionet fillestare
        return super().reset()

    def step(self, robot_actions):

        # Nuk lejojme levizje pas perfundimit
        if self.episode_finished:
            raise RuntimeError(
                "Episode finished! Call reset() first."
            )

        # Ekzekutojme veprimet e roboteve
        states, rewards, done = super().step(
            robot_actions
        )

        # Rrisim numeruesin e hapave
        self.current_step += 1

        # Kontrollojme nese arritem kufirin
        truncated = self.current_step >= self.max_steps

        # Episodi perfundon kur kryhen detyrat
        # ose kur arrihet kufiri i hapave
        self.episode_finished = done or truncated

        return states, rewards, done, truncated

# Nga qeliza origjinale 36
def encode_state_with_obstacles(state, grid):

    # Marrim 12 vlerat ekzistuese
    base_vector = encode_robot_state(
        state,
        grid_shape=grid.shape
    )

    # Pozicioni aktual i robotit
    y, x = state["position"]

    # Kater drejtimet e levizjes
    directions = [
        (-1, 0),  # Lart
        (1, 0),   # Poshte
        (0, -1),  # Majtas
        (0, 1)    # Djathtas
    ]

    # Lista e pengesave perreth robotit
    obstacle_info = []

    for dy, dx in directions:

        ny = y + dy
        nx = x + dx

        # Kontrollojme nese pozicioni eshte
        # jashte kufijve te fabrikes
        if not (
            0 <= ny < grid.shape[0]
            and 0 <= nx < grid.shape[1]
        ):
            obstacle_info.append(1.0)

        # Kontrollojme nese ka pengese
        elif grid[ny, nx] == 1:
            obstacle_info.append(1.0)

        # Pozicioni eshte i lire
        else:
            obstacle_info.append(0.0)

    # Bashkojme 12 vlerat me 4 vlerat e reja
    full_vector = np.concatenate([
        base_vector,
        np.array(obstacle_info, dtype=np.float32)
    ])

    return full_vector

# Nga qeliza origjinale 37
class FinalMultiRobotEnvironment(
    TrainingMultiRobotEnvironment
):

    def __init__(self, warehouse, robots,
                 assignments, max_steps=100):

        # Inicializojme mjedisin ekzistues
        super().__init__(
            warehouse,
            robots,
            assignments,
            max_steps=max_steps
        )

        # Madhesia e re e State Vector
        self.state_size = 16

    def encode_states(self, states):

        # Kthejme gjendjet ne vektore numerike
        encoded = {}

        for name, state in states.items():

            encoded[name] = encode_state_with_obstacles(
                state,
                self.env.warehouse
            )

        return encoded

    def reset(self):

        # Fillojme episod te ri
        self.current_step = 0
        self.episode_finished = False

        # Marrim gjendjet origjinale
        states = self.env.reset()

        # Kthejme vektoret me 16 vlera
        return self.encode_states(states)

    def step(self, robot_actions):

        # Kontrollojme nese episodi ka perfunduar
        if self.episode_finished:
            raise RuntimeError(
                "Episode finished! Call reset() first."
            )

        # Ekzekutojme veprimet ne mjedis
        states, rewards, done = self.env.step(
            robot_actions
        )

        # Rrisim numeruesin e hapave
        self.current_step += 1

        # Kontrollojme kufirin e hapave
        truncated = self.current_step >= self.max_steps

        # Kontrollojme perfundimin e episodit
        self.episode_finished = done or truncated

        # Kodojme gjendjet me pengesa
        encoded_states = self.encode_states(states)

        return encoded_states, rewards, done, truncated

# Nga qeliza origjinale 39
class FixedMultiRobotEnvironment(FinalMultiRobotEnvironment):

    def reset(self):

        # Rikthejme harten ne gjendjen origjinale
        self.env.warehouse = (
            self.env.original_warehouse.copy()
        )

        # Largojme te gjitha pengesat dinamike
        self.env.dynamic_obstacles.clear()

        # Therrasim reset() nga klasa ekzistuese
        # per te rikthyer pozicionet dhe gjendjet
        return super().reset()

# Nga qeliza origjinale 43
class DQN(nn.Module):
    def __init__(self, state_size=16, action_size=5):
        super(DQN, self).__init__()

        # Neural network layers
        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, state):
        return self.network(state)

# Nga qeliza origjinale 45
class ReplayMemory:
    def __init__(self, capacity=10000):
        self.memory = deque(maxlen=capacity)

    # Store one experience
    def push(self, state, action, reward, next_state, done):
        self.memory.append(
            (state, action, reward, next_state, done)
        )

    # Select random experiences for training
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    # Return number of stored experiences
    def __len__(self):
        return len(self.memory)

# Nga qeliza origjinale 48
def train_dqn(memory, model, optimizer, batch_size=32):

    # Check if enough experiences exist
    if len(memory) < batch_size:
        return None

    # Sample experiences from memory
    batch = memory.sample(batch_size)

    states, actions, rewards, next_states, dones = zip(*batch)

    # Convert data efficiently into tensors
    states = torch.as_tensor(
        np.asarray(states, dtype=np.float32),
        dtype=torch.float32,
        device=device
    )

    next_states = torch.as_tensor(
        np.asarray(next_states, dtype=np.float32),
        dtype=torch.float32,
        device=device
    )

    actions = torch.tensor(actions, dtype=torch.long, device=device)
    rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
    dones = torch.tensor(dones, dtype=torch.float32, device=device)

    # Calculate current Q-values
    current_q = model(states).gather(
        1, actions.unsqueeze(1)
    ).squeeze(1)

    # Calculate target Q-values
    with torch.no_grad():
        next_q = model(next_states).max(dim=1)[0]
        target_q = rewards + gamma * next_q * (1 - dones)

    # Calculate loss
    loss = F.mse_loss(current_q, target_q)

    # Update neural network
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()

# Nga qeliza origjinale 60
def distance_to_target(position, target):
    # Distanca Manhattan
    return (
        abs(position[0] - target[0])
        + abs(position[1] - target[1])
    )

# Nga qeliza origjinale 60
def progress_reward(old_position, new_position, target):
    # Distanca para levizjes
    old_distance = distance_to_target(
        old_position, target
    )

    # Distanca pas levizjes
    new_distance = distance_to_target(
        new_position, target
    )

    # +2 kur afrohet, -2 kur largohet
    return 2 * (old_distance - new_distance)

# Nga qeliza origjinale 62
class ProgressRewardEnvironment(FixedMultiRobotEnvironment):

    def step(self, robot_actions):

        # Ruajme pozicionet para levizjes
        old_positions = self.env.positions.copy()

        # Ruajme objektivin aktual te secilit robot
        old_targets = {}

        for name in old_positions:
            task = self.env.assignments[name]

            if self.env.carrying[name]:
                old_targets[name] = task["delivery"]
            else:
                old_targets[name] = task["pickup"]

        # Ekzekutojme hapin origjinal
        states, rewards, done, truncated = super().step(
            robot_actions
        )

        # Pozicionet pas levizjes
        new_positions = self.env.positions

        # Shtojme shperblimin per perparim
        for name in old_positions:

            extra_reward = progress_reward(
                old_positions[name],
                new_positions[name],
                old_targets[name]
            )

            rewards[name] += extra_reward

        return states, rewards, done, truncated

available_robots = robots.copy()
task_assignments = {}
for task in sorted(tasks,key=lambda x:x["priority"],reverse=True):
    chosen = min(available_robots, key=lambda n:(heuristic(available_robots[n],task["pickup"]),n))
    task_assignments[chosen] = task
    del available_robots[chosen]
actions = {0:(-1,0),1:(1,0),2:(0,-1),3:(0,1),4:(0,0)}


# Dashboard adapter. The original recovery definitions above are unchanged.
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
GOALS = {name: task['delivery'] for name, task in task_assignments.items()}
# CELL 179 saved grid, then CELL 182 clears the two blocked destinations.
VISUAL_GRID = warehouse.copy()
VISUAL_GRID[1, 6] = VISUAL_GRID[8, 5] = 1
for goal in GOALS.values():
    VISUAL_GRID[goal] = 0

# CELL 190's exact movement function, extracted into this module.
def safe_next_step(button):
    global sim_step, sim_positions, sim_routes

    current = dict(sim_positions)
    names = list(current.keys())

    # Planifikimi i levizjeve te ardhshme
    proposed = {}

    for name in names:
        route = sim_routes.get(name)

        if route and len(route) > 1:
            proposed[name] = route[1]
        else:
            proposed[name] = current[name]

    # Fillimisht te gjithe presin.
    approved = dict(current)
    waiting = set(names)

    # Jep perparesi sipas renditjes se roboteve.
    # Nje robot leviz vetem nese destinacioni i tij
    # nuk eshte i zene ose i rezervuar.
    changed = True

    while changed:
        changed = False

        for name in names:
            if name not in waiting:
                continue

            target = proposed[name]

            if target == current[name]:
                waiting.remove(name)
                continue

            # Mos lejo hyrjen ne qelize te zene
            # nga nje robot qe ende nuk eshte larguar.
            occupied = {
                approved[other]
                for other in names
                if other != name
            }

            if target in occupied:
                continue

            # Mos lejo shkembimin e pozicioneve.
            swap = any(
                target == current[other]
                and proposed[other] == current[name]
                for other in names
                if other != name
            )

            if swap:
                continue

            approved[name] = target
            waiting.remove(name)
            changed = True

    # Verifikimi final para zbatimit
    final_positions = list(approved.values())

    if len(final_positions) != len(set(final_positions)):
        draw_simulation("WARNING: Levizja u anulua.")
        return

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (
                approved[a] == current[b]
                and approved[b] == current[a]
                and current[a] != current[b]
            ):
                draw_simulation("WARNING: Swap collision - levizja u anulua.")
                return

    # Zbato vetem levizjet e miratuara
    sim_positions.update(approved)
    sim_step += 1

    sim_routes = {
        name: astar(sim_grid, pos, goals[name])
        for name, pos in sim_positions.items()
    }

    moved = [
        name for name in names
        if approved[name] != current[name]
    ]

    stopped = [
        name for name in names
        if approved[name] == current[name]
        and proposed[name] != current[name]
    ]

    message = (
        f"Safe Step {sim_step}\n"
        f"Moved: {moved}\n"
        f"Waiting: {stopped}\n"
        "Collision check: PASS"
    )

    draw_simulation(message)

class VisualSimulation:
    """Per-session adapter for the original CELL 188/190 A* demonstration."""
    def __init__(self):
        import types
        self.state = dict(sim_grid=VISUAL_GRID.copy(), sim_positions=robots.copy(),
                          sim_step=0, goals=GOALS, astar=astar)
        self.state['draw_simulation'] = self.message_changed
        self.replan()
        self._step = types.FunctionType(safe_next_step.__code__, self.state)
        self.message = 'Ready'
        self.history = [self.positions.copy()]
        self.dynamic = set()
        self.collisions = 0
        self.done = False

    def message_changed(self, text=''):
        self.message = text

    @property
    def positions(self): return self.state['sim_positions']
    @property
    def grid(self): return self.state['sim_grid']
    @property
    def routes(self): return self.state['sim_routes']
    @property
    def steps(self): return self.state['sim_step']
    @property
    def completed(self): return {n: p == GOALS[n] for n,p in self.positions.items()}
    @property
    def carrying(self): return {}

    def replan(self):
        self.state['sim_routes'] = {n: astar(self.grid, p, GOALS[n]) for n,p in self.positions.items()}

    def add_obstacle(self, pos):
        if pos in self.positions.values() or pos in GOALS.values() or self.grid[pos] == 1:
            self.message = 'Obstacle rejected: occupied, destination or existing obstacle.'
            return False
        self.grid[pos] = 1
        self.dynamic.add(pos)
        self.replan()
        self.done = False
        self.message = f'Obstacle {pos} added; paths replanned.'
        return True

    def step(self):
        if self.done: return
        before = self.positions.copy()
        self._step(None)
        self.history.append(self.positions.copy())
        self.collisions += collision_count(before, self.positions)
        if all(self.completed.values()):
            self.done = True
            self.message = 'All three robots reached their destinations.'
        elif before == self.positions or self.steps >= 100:
            self.done = True
            self.message += '\nStopped: no progress or step limit. Reset or add an obstacle to replan.'


def collision_count(before, after):
    names = list(after)
    return sum(v-1 for v in Counter(after.values()).values()) + sum(
        before[a] != before[b] and after[a] == before[b] and after[b] == before[a]
        for i,a in enumerate(names) for b in names[i+1:])


def load_saved_model(path=ROOT / 'madqn_final_model.pth'):
    model = DQN()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    return model


class MADQNSimulation:
    """CELL 143 environment + CELL 147 greedy inference; no training."""
    def __init__(self, model):
        self.model = model
        self.env = ProgressRewardEnvironment(warehouse.copy(), robots.copy(), copy.deepcopy(task_assignments), max_steps=100)
        self.states = self.env.reset()
        self.history = [self.positions.copy()]
        self.dynamic = set()
        self.collisions = 0
        self.done = False
        self.reward = 0.0
        self.message = 'Saved model ready; no training.'
        self.last_actions = {}

    @property
    def positions(self): return self.env.env.positions
    @property
    def grid(self): return self.env.env.warehouse
    @property
    def routes(self): return {}  # no invented A* paths for MADQN
    @property
    def steps(self): return self.env.current_step
    @property
    def completed(self): return self.env.env.completed
    @property
    def carrying(self): return self.env.env.carrying

    def step(self):
        if self.done: return
        before = self.positions.copy()
        with torch.inference_mode():
            self.last_actions = {n:int(self.model(torch.as_tensor(np.asarray(s,dtype=np.float32)).unsqueeze(0)).argmax(dim=1).item()) for n,s in self.states.items()}
        self.states, rewards, done, truncated = self.env.step(self.last_actions)
        self.reward += sum(rewards.values())
        self.history.append(self.positions.copy())
        self.collisions += collision_count(before, self.positions)
        self.done = bool(done or truncated)
        self.message = f'Actions: {self.last_actions}'
        if self.done:
            self.message += '\nEpisode ended: ' + ('all deliveries complete' if all(self.completed.values()) else 'step limit or environment termination')
