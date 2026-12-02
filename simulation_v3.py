"""Live adapter for notebook CELL 147, 149C and 149D; no training."""
import copy
import numpy as np
import torch
import simulation as sim


class HybridSimulation(sim.MADQNSimulation):
    """Run the saved policy, then replay the notebook's Robot 2 A* recovery.

    The original demonstration recovers only Robot 2; other incomplete
    deliveries are not silently repaired. The recovery has its own step budget.
    """
    def __init__(self, model):
        super().__init__(model)
        self.phase = 'MADQN'
        self.policy_steps = 0
        self.recovery_steps = 0
        self.agreements = 0
        self.recovery_path = []
        self.policy_deliveries = None
        self.policy_reward = None
        self.recovery_reward = 0.0
        self.recovery_robot = 'Robot 2'
        self.message = 'Saved MADQN policy ready; A* recovery follows if eligible.'

    @property
    def steps(self):
        return self.policy_steps + self.recovery_steps

    @property
    def routes(self):
        if self.phase == 'A* recovery' and not self.done:
            return {self.recovery_robot: self.recovery_path[self.recovery_steps:]}
        return {}

    def _begin_recovery(self):
        self.policy_deliveries = sum(self.completed.values())
        self.policy_reward = self.reward
        name = self.recovery_robot
        if all(self.completed.values()):
            self.message = 'All deliveries completed by MADQN; no recovery needed.'
            return
        if self.completed[name] or not self.carrying[name]:
            self.message = 'Recovery not applicable: CELL 149D requires Robot 2 carrying an undelivered package.'
            return
        old = self.env.env
        safe_map = self.grid.copy()
        for other, pos in self.positions.items():
            if other != name:
                safe_map[tuple(pos)] = 1
        path = sim.astar(safe_map, tuple(self.positions[name]), tuple(old.assignments[name]['delivery']))
        if not path or len(path) < 2:
            self.message = 'No usable A* recovery path found.'
            return
        # CELL 149C: fresh episode restores the actual terminal state.
        env = sim.ProgressRewardEnvironment(self.grid.copy(), sim.robots,
                                             copy.deepcopy(old.assignments), max_steps=100)
        env.reset()
        for attr in ('positions', 'carrying', 'completed'):
            setattr(env.env, attr, copy.deepcopy(getattr(old, attr)))
        self.env = env
        self.states = env.encode_states(env.env.get_states())
        self.recovery_path = path
        self.phase = 'A* recovery'
        self.done = False
        self.message = f'MADQN ended at {self.policy_steps} steps; planned {len(path)-1} A* recovery steps for Robot 2.'

    def step(self):
        if self.done:
            return
        if self.phase == 'MADQN':
            super().step()
            self.policy_steps = self.env.current_step
            if self.done:
                self._begin_recovery()
            return
        name = self.recovery_robot
        before = self.positions.copy()
        current = tuple(before[name])
        next_pos = tuple(self.recovery_path[self.recovery_steps + 1])
        movement = (next_pos[0]-current[0], next_pos[1]-current[1])
        action_map = {(-1,0):0, (1,0):1, (0,-1):2, (0,1):3, (0,0):4}
        astar_action = action_map[movement]
        state = self.env.encode_states(self.env.env.get_states())[name]
        with torch.inference_mode():
            proposal = int(self.model(torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)).argmax(dim=1).item())
        self.agreements += int(proposal == astar_action)
        self.last_actions = {n:4 for n in before}
        self.last_actions[name] = astar_action
        self.states, rewards, done, truncated = self.env.step(self.last_actions)
        increment = sum(rewards.values())
        self.reward += increment
        self.recovery_reward += increment
        self.recovery_steps += 1
        self.history.append(self.positions.copy())
        self.collisions += sim.collision_count(before, self.positions)
        actual = tuple(self.positions[name])
        self.message = f'Recovery {self.recovery_steps}: {current} → {actual} | MADQN proposal={proposal}, A* action={astar_action}'
        if actual != next_pos:
            self.done = True
            self.message += '\nStopped: actual movement differed from the planned path.'
        elif done or truncated or self.completed[name] or self.recovery_steps >= len(self.recovery_path)-1:
            self.done = True
            self.message += '\n' + ('All deliveries completed.' if all(self.completed.values()) else 'Recovery ended with incomplete deliveries.')
