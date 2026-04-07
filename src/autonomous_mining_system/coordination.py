from __future__ import annotations

import heapq
from collections import defaultdict

import networkx as nx

from .environment import DumpEnvironment
from .models import DumpTask, Reservation, TruckMode, TruckState


class ReservationTable:
    def __init__(self, env: DumpEnvironment, time_bin_s: float = 1.0) -> None:
        self.env = env
        self.time_bin_s = time_bin_s
        self._slots: dict[tuple[int, int, int], str] = {}

    def clear_old(self, current_time_s: float, keep_horizon_s: float) -> None:
        min_bin = int((current_time_s - keep_horizon_s) / self.time_bin_s)
        remove_keys = [k for k in self._slots.keys() if k[2] < min_bin]
        for key in remove_keys:
            self._slots.pop(key, None)

    def try_reserve(
        self,
        truck_id: str,
        path: list[tuple[float, float]],
        t_start_s: float,
    ) -> tuple[bool, list[str], Reservation]:
        blockers: set[str] = set()
        cells: list[tuple[int, int]] = []
        keys: list[tuple[int, int, int]] = []

        for idx, (x, y) in enumerate(path):
            gx, gy = self.env.world_to_grid(x, y)
            tb = int((t_start_s + idx * self.time_bin_s) / self.time_bin_s)
            key = (gx, gy, tb)
            owner = self._slots.get(key)
            if owner is not None and owner != truck_id:
                blockers.add(owner)
            keys.append(key)
            cells.append((gx, gy))

        if blockers:
            reservation = Reservation(
                truck_id=truck_id,
                cells=cells,
                t_start=t_start_s,
                t_end=t_start_s + len(path) * self.time_bin_s,
            )
            return False, sorted(blockers), reservation

        for key in keys:
            self._slots[key] = truck_id
        reservation = Reservation(
            truck_id=truck_id,
            cells=cells,
            t_start=t_start_s,
            t_end=t_start_s + len(path) * self.time_bin_s,
        )
        return True, [], reservation


class CoordinationManager:
    def __init__(self, env: DumpEnvironment) -> None:
        self.env = env
        self.reservations = ReservationTable(env)
        self.wait_for_graph = nx.DiGraph()
        self.deadlock_count = 0

    def priority_queue(self, trucks: list[TruckState], current_time_s: float) -> list[tuple[float, str]]:
        queue: list[tuple[float, str]] = []
        for t in trucks:
            waiting_bonus = max(0.0, current_time_s - t.waiting_since_s) if t.mode == TruckMode.WAITING else 0.0
            priority = -(
                0.8 * t.payload_tons
                + 0.15 * t.dumps_completed
                + 0.9 * waiting_bonus
            )
            heapq.heappush(queue, (priority, t.truck_id))
        return queue

    def reserve_task_paths(
        self,
        tasks: list[DumpTask],
        current_time_s: float,
        horizon_s: float,
    ) -> tuple[list[DumpTask], dict[str, list[str]], list[Reservation]]:
        self.reservations.clear_old(current_time_s=current_time_s, keep_horizon_s=horizon_s)

        accepted: list[DumpTask] = []
        blockers_map: dict[str, list[str]] = {}
        reservation_list: list[Reservation] = []

        for task in tasks:
            ok, blockers, reservation = self.reservations.try_reserve(
                truck_id=task.truck_id,
                path=task.planned_path,
                t_start_s=current_time_s,
            )
            reservation_list.append(reservation)
            if ok:
                accepted.append(task)
                self.wait_for_graph.add_node(task.truck_id)
            else:
                blockers_map[task.truck_id] = blockers
                self.wait_for_graph.add_node(task.truck_id)
                for b in blockers:
                    self.wait_for_graph.add_edge(task.truck_id, b)
        return accepted, blockers_map, reservation_list

    def resolve_deadlocks(self) -> set[str]:
        blocked: set[str] = set()
        try:
            cycles = list(nx.simple_cycles(self.wait_for_graph))
        except nx.NetworkXNoCycle:
            cycles = []
        if cycles:
            self.deadlock_count += len(cycles)
            # keep first truck in each cycle active, block others for this step
            for cyc in cycles:
                if len(cyc) <= 1:
                    continue
                for truck_id in cyc[1:]:
                    blocked.add(truck_id)
        self.wait_for_graph.clear()
        return blocked

