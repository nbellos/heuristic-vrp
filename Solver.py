"""Solver for Selective VRP with Family Constraints"""
import random
from Model import Solution, Route


class RelocationMove:
    def __init__(self):
        self.originRoutePosition = None
        self.targetRoutePosition = None
        self.originNodePosition = None
        self.targetNodePosition = None
        self.costChangeOriginRt = None
        self.costChangeTargetRt = None
        self.moveCost = None
    
    def Initialize(self):
        self.originRoutePosition = None
        self.targetRoutePosition = None
        self.originNodePosition = None
        self.targetNodePosition = None
        self.costChangeOriginRt = None
        self.costChangeTargetRt = None
        self.moveCost = 10 ** 9


class SwapMove:
    def __init__(self):
        self.positionOfFirstRoute = None
        self.positionOfSecondRoute = None
        self.positionOfFirstNode = None
        self.positionOfSecondNode = None
        self.costChangeFirstRt = None
        self.costChangeSecondRt = None
        self.moveCost = None
    
    def Initialize(self):
        self.positionOfFirstRoute = None
        self.positionOfSecondRoute = None
        self.positionOfFirstNode = None
        self.positionOfSecondNode = None
        self.costChangeFirstRt = None
        self.costChangeSecondRt = None
        self.moveCost = 10 ** 9


class TwoOptMove:
    def __init__(self):
        self.positionOfFirstRoute = None
        self.positionOfSecondRoute = None
        self.positionOfFirstNode = None
        self.positionOfSecondNode = None
        self.moveCost = None
    
    def Initialize(self):
        self.positionOfFirstRoute = None
        self.positionOfSecondRoute = None
        self.positionOfFirstNode = None
        self.positionOfSecondNode = None
        self.moveCost = 10 ** 9


class Solver:
    def __init__(self, model, seed=1):
        self.model = model
        self.seed = seed
        random.seed(seed)
        self.sol = None
        
    def solve_baseline(self):
        """Build baseline solution: try deficit-aware construction, fallback to old method"""
        if self.solve_baseline_deficit_insertion():
            return self.sol
        
        self.sol = Solution()
        selected_nodes = self._select_nodes_by_proximity()
        route_assignments = self._pack_nodes_best_fit(selected_nodes)
        self._route_nodes(route_assignments)
        self.sol.cost = sum(rt.cost for rt in self.sol.routes)
        return self.sol
    
    def _select_nodes_by_proximity(self):
        """For each family f, select fam_req[f] nodes with smallest cost_matrix[0][node]"""
        selected = []
        selected_set = set()
        
        for family in self.model.families:
            # Get all nodes in this family
            family_nodes = family.nodes.copy()
            
            # Sort by distance to depot (cost_matrix[0][node.id])
            family_nodes.sort(key=lambda n: self.model.cost_matrix[0][n.id])
            
            # Select first fam_req[f] nodes
            for i in range(family.required):
                if i < len(family_nodes):
                    node = family_nodes[i]
                    selected.append(node)
                    selected_set.add(node.id)
        
        return selected
    
    def _pack_nodes_best_fit(self, selected_nodes):
        """Pack nodes using Best-Fit Decreasing algorithm into exactly 13 vehicles.
        Uses restart logic with tie-break shuffling for equal-demand nodes.
        Returns: list of lists, each inner list contains nodes assigned to a route.
        """
        max_restarts = 20
        
        for restart_attempt in range(max_restarts):
            # Group nodes by demand and shuffle within groups for tie-breaking
            nodes_by_demand = {}
            for node in selected_nodes:
                if node.demand not in nodes_by_demand:
                    nodes_by_demand[node.demand] = []
                nodes_by_demand[node.demand].append(node)
            
            # Sort by demand (descending), shuffle within equal-demand groups
            sorted_nodes = []
            for demand in sorted(nodes_by_demand.keys(), reverse=True):
                group = nodes_by_demand[demand].copy()
                random.shuffle(group)  # Tie-break shuffling
                sorted_nodes.extend(group)
            
            # Initialize 13 routes (bins)
            routes = [[] for _ in range(self.model.vehicles)]
            route_loads = [0] * self.model.vehicles
            
            # Pack each node
            packing_failed = False
            for node in sorted_nodes:
                best_route_idx = None
                best_remaining_capacity = float('inf')
                
                # Find route with smallest remaining capacity that fits
                for route_idx in range(self.model.vehicles):
                    remaining_capacity = self.model.capacity - route_loads[route_idx]
                    if node.demand <= remaining_capacity:
                        if remaining_capacity < best_remaining_capacity:
                            best_remaining_capacity = remaining_capacity
                            best_route_idx = route_idx
                
                if best_route_idx is None:
                    # Packing failed - try restart with different tie-break
                    packing_failed = True
                    break
                
                # Assign node to best route
                routes[best_route_idx].append(node)
                route_loads[best_route_idx] += node.demand
            
            if not packing_failed:
                return routes
        
        # If we get here, all restarts failed
        raise ValueError(f"Failed to pack nodes after {max_restarts} restart attempts")
    
    def _route_nodes(self, route_assignments):
        """Route nodes within each route using Nearest Neighbor heuristic"""
        depot = self.model.depot
        
        for route_idx, nodes in enumerate(route_assignments):
            if len(nodes) == 0:
                # Empty route - just depot
                route = Route(route_id=route_idx, 
                             sequence_of_nodes=[depot], 
                             capacity=self.model.capacity,
                             cost=0.0, 
                             load=0.0)
            else:
                # Nearest Neighbor routing
                route_sequence = self._nearest_neighbor_route(nodes)
                route = Route(route_id=route_idx,
                             sequence_of_nodes=route_sequence,
                             capacity=self.model.capacity,
                             cost=0.0,
                             load=0.0)
                # Calculate route cost and load
                self._calculate_route_cost_load(route)
            
            self.sol.routes.append(route)
    
    def _nearest_neighbor_route(self, nodes):
        """Build route using Nearest Neighbor: start at depot, always go to nearest unvisited node"""
        if len(nodes) == 0:
            return [self.model.depot]
        
        depot = self.model.depot
        unvisited = set(nodes)
        route = [depot]
        current = depot
        
        while unvisited:
            # Find nearest unvisited node
            nearest = None
            nearest_cost = float('inf')
            
            for node in unvisited:
                cost = self.model.cost_matrix[current.id][node.id]
                if cost < nearest_cost:
                    nearest_cost = cost
                    nearest = node
            
            if nearest:
                route.append(nearest)
                unvisited.remove(nearest)
                current = nearest
        
        # Return to depot
        route.append(depot)
        return route
    
    def _clean_route(self, route):
        """Clean route: remove None values and ensure depot at start/end"""
        route.sequence_of_nodes = [n for n in route.sequence_of_nodes if n is not None]
        if len(route.sequence_of_nodes) == 0:
            route.sequence_of_nodes = [self.model.depot]
        else:
            if route.sequence_of_nodes[0] != self.model.depot:
                route.sequence_of_nodes.insert(0, self.model.depot)
            if route.sequence_of_nodes[-1] != self.model.depot:
                route.sequence_of_nodes.append(self.model.depot)
    
    def _calculate_route_cost_load(self, route):
        """Calculate and update route cost and load"""
        self._clean_route(route)
        route.cost = 0.0
        route.load = 0.0
        
        for i in range(len(route.sequence_of_nodes) - 1):
            node_a = route.sequence_of_nodes[i]
            node_b = route.sequence_of_nodes[i + 1]
            route.cost += self.model.cost_matrix[node_a.id][node_b.id]
            if not node_a.is_depot:
                route.load += node_a.demand
    
    def solve_baseline_deficit_insertion(self):
        """Deficit-aware cheapest insertion construction with restart mechanism"""
        max_restarts = 30
        depot = self.model.depot
        
        for restart_attempt in range(max_restarts):
            self.sol = Solution()
            used_nodes = set()
            deficit = [family.required for family in self.model.families]
            
            for i in range(self.model.vehicles):
                route = Route(route_id=i,
                             sequence_of_nodes=[depot, depot],
                             capacity=self.model.capacity,
                             cost=0.0,
                             load=0.0)
                self.sol.routes.append(route)
            
            failed_families = set()
            while any(d > 0 for d in deficit):
                families_with_deficit = [(i, d) for i, d in enumerate(deficit) if d > 0 and i not in failed_families]
                if not families_with_deficit:
                    break
                
                families_with_deficit.sort(key=lambda x: x[1], reverse=True)
                max_deficit = families_with_deficit[0][1]
                candidates = [f for f in families_with_deficit if f[1] == max_deficit]
                chosen_family_idx = random.choice(candidates)[0]
                chosen_family = self.model.families[chosen_family_idx]
                
                rcl = []
                for node in chosen_family.nodes:
                    if node.id in used_nodes:
                        continue
                    
                    for route_idx, route in enumerate(self.sol.routes):
                        remaining_capacity = route.capacity - route.load
                        if node.demand > remaining_capacity:
                            continue
                        
                        for pos in range(len(route.sequence_of_nodes) - 1):
                            prev_node = route.sequence_of_nodes[pos]
                            next_node = route.sequence_of_nodes[pos + 1]
                            
                            insertion_cost = (self.model.cost_matrix[prev_node.id][node.id] +
                                            self.model.cost_matrix[node.id][next_node.id] -
                                            self.model.cost_matrix[prev_node.id][next_node.id])
                            
                            rcl.append((insertion_cost, node, route_idx, pos))
                
                if not rcl:
                    failed_families.add(chosen_family_idx)
                    if len(failed_families) == len([d for d in deficit if d > 0]):
                        break
                    continue
                
                failed_families.clear()
                rcl.sort(key=lambda x: x[0])
                rcl_size = min(20, len(rcl))
                selected = random.choice(rcl[:rcl_size])
                _, node, route_idx, pos = selected
                
                route = self.sol.routes[route_idx]
                route.sequence_of_nodes.insert(pos + 1, node)
                route.load += node.demand
                self._calculate_route_cost_load(route)
                
                used_nodes.add(node.id)
                deficit[chosen_family_idx] -= 1
            
            if all(d == 0 for d in deficit):
                self.sol.cost = sum(rt.cost for rt in self.sol.routes)
                return True
        
        return False
    
    # ========== Local Search Operators ==========
    
    def find_best_relocation_move(self, rm):
        """Find best relocation move (move node from one route to another)"""
        for origin_route_idx in range(len(self.sol.routes)):
            rt1 = self.sol.routes[origin_route_idx]
            if len(rt1.sequence_of_nodes) <= 2:  # Skip empty or single-node routes
                continue
            
            for target_route_idx in range(len(self.sol.routes)):
                rt2 = self.sol.routes[target_route_idx]
                
                for origin_node_idx in range(1, len(rt1.sequence_of_nodes) - 1):
                    B = rt1.sequence_of_nodes[origin_node_idx]
                    
                    for target_node_idx in range(len(rt2.sequence_of_nodes) - 1):
                        # Skip invalid moves
                        if origin_route_idx == target_route_idx and \
                           (target_node_idx == origin_node_idx or target_node_idx == origin_node_idx - 1):
                            continue
                        
                        A = rt1.sequence_of_nodes[origin_node_idx - 1]
                        C = rt1.sequence_of_nodes[origin_node_idx + 1]
                        F = rt2.sequence_of_nodes[target_node_idx]
                        G = rt2.sequence_of_nodes[target_node_idx + 1]
                        
                        # Check capacity if moving between routes
                        if rt1 != rt2:
                            if rt2.load + B.demand > rt2.capacity:
                                continue
                        
                        # Calculate cost change
                        cost_added = (self.model.cost_matrix[A.id][C.id] + 
                                     self.model.cost_matrix[F.id][B.id] + 
                                     self.model.cost_matrix[B.id][G.id])
                        cost_removed = (self.model.cost_matrix[A.id][B.id] + 
                                       self.model.cost_matrix[B.id][C.id] + 
                                       self.model.cost_matrix[F.id][G.id])
                        
                        origin_rt_cost_change = (self.model.cost_matrix[A.id][C.id] - 
                                                self.model.cost_matrix[A.id][B.id] - 
                                                self.model.cost_matrix[B.id][C.id])
                        target_rt_cost_change = (self.model.cost_matrix[F.id][B.id] + 
                                                self.model.cost_matrix[B.id][G.id] - 
                                                self.model.cost_matrix[F.id][G.id])
                        
                        move_cost = cost_added - cost_removed
                        
                        if move_cost < rm.moveCost and abs(move_cost) > 1e-6:
                            rm.originRoutePosition = origin_route_idx
                            rm.targetRoutePosition = target_route_idx
                            rm.originNodePosition = origin_node_idx
                            rm.targetNodePosition = target_node_idx
                            rm.costChangeOriginRt = origin_rt_cost_change
                            rm.costChangeTargetRt = target_rt_cost_change
                            rm.moveCost = move_cost
    
    def apply_relocation_move(self, rm):
        """Apply relocation move"""
        if rm.originRoutePosition is None:
            return
        
        origin_rt = self.sol.routes[rm.originRoutePosition]
        target_rt = self.sol.routes[rm.targetRoutePosition]
        
        if rm.originNodePosition >= len(origin_rt.sequence_of_nodes):
            return
        
        B = origin_rt.sequence_of_nodes[rm.originNodePosition]
        
        if B is None or B.is_depot:
            return
        
        # Remove from origin route
        del origin_rt.sequence_of_nodes[rm.originNodePosition]
        
        # Insert into target route
        if origin_rt == target_rt:
            # Same route - adjust position
            if rm.originNodePosition < rm.targetNodePosition:
                target_rt.sequence_of_nodes.insert(rm.targetNodePosition, B)
            else:
                target_rt.sequence_of_nodes.insert(rm.targetNodePosition + 1, B)
            origin_rt.cost += rm.moveCost
        else:
            # Different routes
            target_rt.sequence_of_nodes.insert(rm.targetNodePosition + 1, B)
            origin_rt.cost += rm.costChangeOriginRt
            target_rt.cost += rm.costChangeTargetRt
            origin_rt.load -= B.demand
            target_rt.load += B.demand
        
        self._clean_route(origin_rt)
        self._clean_route(target_rt)
        self.sol.cost += rm.moveCost
    
    def find_best_swap_move(self, sm):
        """Find best swap move (swap two nodes between routes)"""
        for first_route_idx in range(len(self.sol.routes)):
            rt1 = self.sol.routes[first_route_idx]
            if len(rt1.sequence_of_nodes) <= 2:
                continue
            
            for second_route_idx in range(first_route_idx, len(self.sol.routes)):
                rt2 = self.sol.routes[second_route_idx]
                if len(rt2.sequence_of_nodes) <= 2:
                    continue
                
                for first_node_idx in range(1, len(rt1.sequence_of_nodes) - 1):
                    start_second = 1
                    if rt1 == rt2:
                        start_second = first_node_idx + 1
                    
                    for second_node_idx in range(start_second, len(rt2.sequence_of_nodes) - 1):
                        a1 = rt1.sequence_of_nodes[first_node_idx - 1]
                        b1 = rt1.sequence_of_nodes[first_node_idx]
                        c1 = rt1.sequence_of_nodes[first_node_idx + 1]
                        
                        a2 = rt2.sequence_of_nodes[second_node_idx - 1]
                        b2 = rt2.sequence_of_nodes[second_node_idx]
                        c2 = rt2.sequence_of_nodes[second_node_idx + 1]
                        
                        move_cost = None
                        cost_change_first = None
                        cost_change_second = None
                        
                        if rt1 == rt2:
                            # Same route
                            if first_node_idx == second_node_idx - 1:
                                # Consecutive nodes
                                cost_removed = (self.model.cost_matrix[a1.id][b1.id] + 
                                              self.model.cost_matrix[b1.id][b2.id] + 
                                              self.model.cost_matrix[b2.id][c2.id])
                                cost_added = (self.model.cost_matrix[a1.id][b2.id] + 
                                            self.model.cost_matrix[b2.id][b1.id] + 
                                            self.model.cost_matrix[b1.id][c2.id])
                                move_cost = cost_added - cost_removed
                            else:
                                # Non-consecutive nodes
                                cost_removed1 = (self.model.cost_matrix[a1.id][b1.id] + 
                                               self.model.cost_matrix[b1.id][c1.id])
                                cost_added1 = (self.model.cost_matrix[a1.id][b2.id] + 
                                              self.model.cost_matrix[b2.id][c1.id])
                                cost_removed2 = (self.model.cost_matrix[a2.id][b2.id] + 
                                                self.model.cost_matrix[b2.id][c2.id])
                                cost_added2 = (self.model.cost_matrix[a2.id][b1.id] + 
                                              self.model.cost_matrix[b1.id][c2.id])
                                move_cost = cost_added1 + cost_added2 - (cost_removed1 + cost_removed2)
                        else:
                            # Different routes - check capacity
                            if rt1.load - b1.demand + b2.demand > rt1.capacity:
                                continue
                            if rt2.load - b2.demand + b1.demand > rt2.capacity:
                                continue
                            
                            cost_removed1 = (self.model.cost_matrix[a1.id][b1.id] + 
                                           self.model.cost_matrix[b1.id][c1.id])
                            cost_added1 = (self.model.cost_matrix[a1.id][b2.id] + 
                                          self.model.cost_matrix[b2.id][c1.id])
                            cost_removed2 = (self.model.cost_matrix[a2.id][b2.id] + 
                                            self.model.cost_matrix[b2.id][c2.id])
                            cost_added2 = (self.model.cost_matrix[a2.id][b1.id] + 
                                          self.model.cost_matrix[b1.id][c2.id])
                            
                            cost_change_first = cost_added1 - cost_removed1
                            cost_change_second = cost_added2 - cost_removed2
                            move_cost = cost_added1 + cost_added2 - (cost_removed1 + cost_removed2)
                        
                        if move_cost < sm.moveCost and abs(move_cost) > 1e-6:
                            sm.positionOfFirstRoute = first_route_idx
                            sm.positionOfSecondRoute = second_route_idx
                            sm.positionOfFirstNode = first_node_idx
                            sm.positionOfSecondNode = second_node_idx
                            sm.costChangeFirstRt = cost_change_first
                            sm.costChangeSecondRt = cost_change_second
                            sm.moveCost = move_cost
    
    def apply_swap_move(self, sm):
        """Apply swap move"""
        if sm.positionOfFirstRoute is None:
            return
        
        rt1 = self.sol.routes[sm.positionOfFirstRoute]
        rt2 = self.sol.routes[sm.positionOfSecondRoute]
        
        if sm.positionOfFirstNode >= len(rt1.sequence_of_nodes) or sm.positionOfSecondNode >= len(rt2.sequence_of_nodes):
            return
        
        b1 = rt1.sequence_of_nodes[sm.positionOfFirstNode]
        b2 = rt2.sequence_of_nodes[sm.positionOfSecondNode]
        
        if b1 is None or b2 is None or b1.is_depot or b2.is_depot:
            return
        
        # Swap nodes
        rt1.sequence_of_nodes[sm.positionOfFirstNode] = b2
        rt2.sequence_of_nodes[sm.positionOfSecondNode] = b1
        
        if rt1 == rt2:
            rt1.cost += sm.moveCost
        else:
            rt1.cost += sm.costChangeFirstRt
            rt2.cost += sm.costChangeSecondRt
            rt1.load = rt1.load - b1.demand + b2.demand
            rt2.load = rt2.load - b2.demand + b1.demand
        
        self._clean_route(rt1)
        self._clean_route(rt2)
        self.sol.cost += sm.moveCost
    
    def find_best_two_opt_move(self, top):
        """Find best 2-opt move"""
        for rt_idx1 in range(len(self.sol.routes)):
            rt1 = self.sol.routes[rt_idx1]
            if len(rt1.sequence_of_nodes) <= 2:
                continue
            
            for rt_idx2 in range(rt_idx1, len(self.sol.routes)):
                rt2 = self.sol.routes[rt_idx2]
                if len(rt2.sequence_of_nodes) <= 2:
                    continue
                
                for node_idx1 in range(len(rt1.sequence_of_nodes) - 1):
                    start2 = 0
                    if rt1 == rt2:
                        start2 = node_idx1 + 2
                    
                    for node_idx2 in range(start2, len(rt2.sequence_of_nodes) - 1):
                        A = rt1.sequence_of_nodes[node_idx1]
                        B = rt1.sequence_of_nodes[node_idx1 + 1]
                        K = rt2.sequence_of_nodes[node_idx2]
                        L = rt2.sequence_of_nodes[node_idx2 + 1]
                        
                        move_cost = 10 ** 9
                        
                        if rt1 == rt2:
                            # Same route
                            if node_idx1 == 0 and node_idx2 == len(rt1.sequence_of_nodes) - 2:
                                continue
                            cost_added = (self.model.cost_matrix[A.id][K.id] + 
                                         self.model.cost_matrix[B.id][L.id])
                            cost_removed = (self.model.cost_matrix[A.id][B.id] + 
                                           self.model.cost_matrix[K.id][L.id])
                            move_cost = cost_added - cost_removed
                        else:
                            # Different routes
                            if node_idx1 == 0 and node_idx2 == 0:
                                continue
                            if node_idx1 == len(rt1.sequence_of_nodes) - 2 and \
                               node_idx2 == len(rt2.sequence_of_nodes) - 2:
                                continue
                            
                            # Check capacity
                            if self._capacity_violated(rt1, node_idx1, rt2, node_idx2):
                                continue
                            
                            # After swap: A->L and K->B (not B->K)
                            cost_added = (self.model.cost_matrix[A.id][L.id] + 
                                         self.model.cost_matrix[K.id][B.id])
                            cost_removed = (self.model.cost_matrix[A.id][B.id] + 
                                           self.model.cost_matrix[K.id][L.id])
                            move_cost = cost_added - cost_removed
                        
                        if move_cost < top.moveCost and abs(move_cost) > 1e-6:
                            top.positionOfFirstRoute = rt_idx1
                            top.positionOfSecondRoute = rt_idx2
                            top.positionOfFirstNode = node_idx1
                            top.positionOfSecondNode = node_idx2
                            top.moveCost = move_cost
    
    def _capacity_violated(self, rt1, node_idx1, rt2, node_idx2):
        """Check if 2-opt move violates capacity constraints"""
        rt1_first_segment_load = 0
        for i in range(node_idx1 + 1):
            rt1_first_segment_load += rt1.sequence_of_nodes[i].demand
        rt1_second_segment_load = rt1.load - rt1_first_segment_load
        
        rt2_first_segment_load = 0
        for i in range(node_idx2 + 1):
            rt2_first_segment_load += rt2.sequence_of_nodes[i].demand
        rt2_second_segment_load = rt2.load - rt2_first_segment_load
        
        if rt1_first_segment_load + rt2_second_segment_load > rt1.capacity:
            return True
        if rt2_first_segment_load + rt1_second_segment_load > rt2.capacity:
            return True
        
        return False
    
    def apply_two_opt_move(self, top):
        """Apply 2-opt move"""
        if top.positionOfFirstRoute is None:
            return
        
        rt1 = self.sol.routes[top.positionOfFirstRoute]
        rt2 = self.sol.routes[top.positionOfSecondRoute]
        
        if rt1 == rt2:
            # Reverse segment within same route
            if top.positionOfFirstNode + 1 >= len(rt1.sequence_of_nodes) or top.positionOfSecondNode + 1 > len(rt1.sequence_of_nodes):
                return
            segment = rt1.sequence_of_nodes[top.positionOfFirstNode + 1:top.positionOfSecondNode + 1]
            rt1.sequence_of_nodes[top.positionOfFirstNode + 1:top.positionOfSecondNode + 1] = list(reversed(segment))
            # Recalculate cost (load stays same)
            old_cost = rt1.cost
            self._calculate_route_cost_load(rt1)
            self.sol.cost += rt1.cost - old_cost
        else:
            # Swap segments between routes
            # Get segments (including depot at end)
            if top.positionOfFirstNode + 1 >= len(rt1.sequence_of_nodes) or top.positionOfSecondNode + 1 >= len(rt2.sequence_of_nodes):
                return
            segment1 = rt1.sequence_of_nodes[top.positionOfFirstNode + 1:]
            segment2 = rt2.sequence_of_nodes[top.positionOfSecondNode + 1:]
            
            # Remove segments
            del rt1.sequence_of_nodes[top.positionOfFirstNode + 1:]
            del rt2.sequence_of_nodes[top.positionOfSecondNode + 1:]
            
            # Add swapped segments
            rt1.sequence_of_nodes.extend(segment2)
            rt2.sequence_of_nodes.extend(segment1)
            
            # Recalculate costs and loads
            old_cost1 = rt1.cost
            old_cost2 = rt2.cost
            self._calculate_route_cost_load(rt1)
            self._calculate_route_cost_load(rt2)
            self.sol.cost += (rt1.cost - old_cost1) + (rt2.cost - old_cost2)
        
        self._clean_route(rt1)
        self._clean_route(rt2)
    
    # ========== VND Framework ==========
    
    def solve_vnd(self, time_limit=240.0, max_iterations=10000):
        """Variable Neighborhood Descent with time and iteration limits"""
        import time
        
        start_time = time.time()
        iteration = 0
        best_solution = self._clone_solution(self.sol)
        
        rm = RelocationMove()
        sm = SwapMove()
        top = TwoOptMove()
        
        k = 0  # Current neighborhood (0=TwoOpt, 1=Swap, 2=Relocation)
        kmax = 2
        
        while k <= kmax:
            # Check time limit
            elapsed = time.time() - start_time
            if elapsed > time_limit:
                break
            
            # Check iteration limit
            if iteration >= max_iterations:
                break
            
            # Initialize operators
            rm.Initialize()
            sm.Initialize()
            top.Initialize()
            
            # Try neighborhood k
            if k == 0:
                # TwoOpt
                self.find_best_two_opt_move(top)
                if top.positionOfFirstRoute is not None and top.moveCost < -1e-6:
                    self.apply_two_opt_move(top)
                    k = 0  # Reset to first neighborhood
                    iteration += 1
                else:
                    k += 1
            elif k == 1:
                # Swap
                self.find_best_swap_move(sm)
                if sm.positionOfFirstRoute is not None and sm.moveCost < -1e-6:
                    self.apply_swap_move(sm)
                    k = 0  # Reset to first neighborhood
                    iteration += 1
                else:
                    k += 1
            elif k == 2:
                # Relocation
                self.find_best_relocation_move(rm)
                if rm.originRoutePosition is not None and rm.moveCost < -1e-6:
                    self.apply_relocation_move(rm)
                    k = 0  # Reset to first neighborhood
                    iteration += 1
                else:
                    k += 1
            
            # Update best solution
            if self.sol.cost < best_solution.cost:
                # Force cost consistency before cloning
                self.sol.cost = sum(rt.cost for rt in self.sol.routes)
                best_solution = self._clone_solution(self.sol)
        
        # Restore best solution and ensure cost consistency
        self.sol = best_solution
        for route in self.sol.routes:
            self._clean_route(route)
            self._calculate_route_cost_load(route)
        self.sol.cost = sum(rt.cost for rt in self.sol.routes)
        return self.sol
    
    def _clone_solution(self, sol):
        """Clone a solution"""
        cloned = Solution()
        cloned.cost = sol.cost
        for rt in sol.routes:
            cloned_rt = Route(route_id=rt.id,
                             sequence_of_nodes=rt.sequence_of_nodes.copy(),
                             capacity=rt.capacity,
                             cost=rt.cost,
                             load=rt.load)
            cloned.routes.append(cloned_rt)
        return cloned
    
    # ========== Same-Family Replacement Operator ==========
    
    def same_family_replacement(self):
        """Try replacing selected nodes with unselected nodes from the same family (cross-route supported)"""
        improved = True
        iterations = 0
        max_iterations = 50
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            
            for family in self.model.families:
                selected_in_family = []
                selected_positions = {}
                
                for route in self.sol.routes:
                    for pos in range(len(route.sequence_of_nodes)):
                        node = route.sequence_of_nodes[pos]
                        if not node.is_depot and node.family.id == family.id:
                            selected_in_family.append(node)
                            selected_positions[node.id] = (route, pos)
                
                selected_ids = {n.id for n in selected_in_family}
                unselected_in_family = [n for n in family.nodes if n.id not in selected_ids]
                
                if not unselected_in_family or not selected_in_family:
                    continue
                
                best_replacement = None
                best_cost_improvement = 0.0
                
                for selected_node in selected_in_family:
                    if selected_node.id not in selected_positions:
                        continue
                    
                    selected_route, selected_pos = selected_positions[selected_node.id]
                    
                    if selected_pos <= 0 or selected_pos >= len(selected_route.sequence_of_nodes) - 1:
                        continue
                    
                    prev_node = selected_route.sequence_of_nodes[selected_pos - 1]
                    next_node = selected_route.sequence_of_nodes[selected_pos + 1]
                    cost_removed = (self.model.cost_matrix[prev_node.id][selected_node.id] + 
                                  self.model.cost_matrix[selected_node.id][next_node.id] - 
                                  self.model.cost_matrix[prev_node.id][next_node.id])
                    
                    temp_route_sequence = selected_route.sequence_of_nodes.copy()
                    temp_route_sequence.pop(selected_pos)
                    
                    for unselected_node in unselected_in_family:
                        best_insert_route = None
                        best_insert_pos = None
                        best_insert_cost = float('inf')
                        
                        for route in self.sol.routes:
                            if route == selected_route:
                                route_sequence = temp_route_sequence
                                adjusted_load = route.load - selected_node.demand
                            else:
                                route_sequence = route.sequence_of_nodes
                                adjusted_load = route.load
                            
                            if adjusted_load + unselected_node.demand > route.capacity:
                                continue
                            
                            for insert_pos in range(len(route_sequence) - 1):
                                ins_prev = route_sequence[insert_pos]
                                ins_next = route_sequence[insert_pos + 1]
                                
                                insert_cost = (self.model.cost_matrix[ins_prev.id][unselected_node.id] + 
                                             self.model.cost_matrix[unselected_node.id][ins_next.id] - 
                                             self.model.cost_matrix[ins_prev.id][ins_next.id])
                                
                                if insert_cost < best_insert_cost:
                                    best_insert_cost = insert_cost
                                    best_insert_route = route
                                    if route == selected_route:
                                        if insert_pos < selected_pos:
                                            best_insert_pos = insert_pos
                                        else:
                                            best_insert_pos = insert_pos + 1
                                    else:
                                        best_insert_pos = insert_pos
                        
                        if best_insert_route is None:
                            continue
                        
                        cost_change = best_insert_cost - cost_removed
                        
                        if cost_change < best_cost_improvement:
                            best_cost_improvement = cost_change
                            best_replacement = {
                                'selected_node': selected_node,
                                'unselected_node': unselected_node,
                                'remove_route': selected_route,
                                'insert_route': best_insert_route,
                                'remove_pos': selected_pos,
                                'insert_pos': best_insert_pos
                            }
                
                if best_replacement and best_cost_improvement < -1e-6:
                    self._apply_same_family_replacement(best_replacement)
                    improved = True
                    break
        
        self.sol.cost = sum(rt.cost for rt in self.sol.routes)
    
    def perturb(self, num_moves=None):
        """Apply random perturbation moves (swaps and relocations) to escape local optima"""
        if num_moves is None:
            num_moves = random.randint(3, 8)
        
        num_swaps = int(num_moves * 0.6)
        num_relocs = num_moves - num_swaps
        
        for _ in range(num_swaps):
            routes_with_nodes = [rt for rt in self.sol.routes if len(rt.sequence_of_nodes) > 2]
            if len(routes_with_nodes) < 1:
                break
            
            rt1 = random.choice(routes_with_nodes)
            node1_idx = random.randint(1, len(rt1.sequence_of_nodes) - 2)
            node1 = rt1.sequence_of_nodes[node1_idx]
            
            if node1 is None or node1.is_depot:
                continue
            
            if len(routes_with_nodes) > 1:
                rt2 = random.choice([r for r in routes_with_nodes if r != rt1])
            else:
                rt2 = rt1
            
            if rt2 == rt1:
                if len(rt1.sequence_of_nodes) <= 3:
                    continue
                node2_idx = random.randint(1, len(rt2.sequence_of_nodes) - 2)
                while node2_idx == node1_idx:
                    node2_idx = random.randint(1, len(rt2.sequence_of_nodes) - 2)
            else:
                if len(rt2.sequence_of_nodes) <= 2:
                    continue
                node2_idx = random.randint(1, len(rt2.sequence_of_nodes) - 2)
            
            node2 = rt2.sequence_of_nodes[node2_idx]
            
            if node2 is None or node2.is_depot:
                continue
            
            if rt1 != rt2:
                if rt1.load - node1.demand + node2.demand > rt1.capacity:
                    continue
                if rt2.load - node2.demand + node1.demand > rt2.capacity:
                    continue
            
            if node1 is not None and node2 is not None:
                rt1.sequence_of_nodes[node1_idx] = node2
                rt2.sequence_of_nodes[node2_idx] = node1
                self._calculate_route_cost_load(rt1)
                self._calculate_route_cost_load(rt2)
        
        for _ in range(num_relocs):
            routes_with_nodes = [rt for rt in self.sol.routes if len(rt.sequence_of_nodes) > 2]
            if len(routes_with_nodes) < 1:
                break
            
            origin_rt = random.choice(routes_with_nodes)
            if len(origin_rt.sequence_of_nodes) <= 2:
                continue
            origin_idx = random.randint(1, len(origin_rt.sequence_of_nodes) - 2)
            
            if origin_idx >= len(origin_rt.sequence_of_nodes):
                continue
            
            node = origin_rt.sequence_of_nodes[origin_idx]
            
            if node is None or node.is_depot:
                continue
            
            target_routes = [rt for rt in self.sol.routes if rt != origin_rt and rt.load + node.demand <= rt.capacity]
            if not target_routes:
                target_routes = [origin_rt]
            
            target_rt = random.choice(target_routes)
            
            if origin_idx >= len(origin_rt.sequence_of_nodes):
                continue
            
            node_to_move = origin_rt.sequence_of_nodes[origin_idx]
            if node_to_move is None or node_to_move.is_depot:
                continue
            
            if target_rt == origin_rt:
                if len(origin_rt.sequence_of_nodes) <= 3:
                    continue
                target_idx = random.randint(0, len(target_rt.sequence_of_nodes) - 1)
                if target_idx == origin_idx or target_idx == origin_idx - 1:
                    continue
                del origin_rt.sequence_of_nodes[origin_idx]
                if target_idx > origin_idx:
                    adjusted_target_idx = target_idx - 1
                    target_rt.sequence_of_nodes.insert(adjusted_target_idx + 1, node_to_move)
                else:
                    target_rt.sequence_of_nodes.insert(target_idx + 1, node_to_move)
            else:
                target_idx = random.randint(0, len(target_rt.sequence_of_nodes) - 1)
                del origin_rt.sequence_of_nodes[origin_idx]
                target_rt.sequence_of_nodes.insert(target_idx + 1, node_to_move)
            
            origin_rt.load -= node_to_move.demand
            target_rt.load += node_to_move.demand
            self._calculate_route_cost_load(origin_rt)
            self._calculate_route_cost_load(target_rt)
        
        for route in self.sol.routes:
            self._clean_route(route)
            self._calculate_route_cost_load(route)
        self.sol.cost = sum(rt.cost for rt in self.sol.routes)
        self.solve_vnd(time_limit=2.0)
    
    def _apply_same_family_replacement(self, replacement):
        """Apply same-family replacement (supports cross-route)"""
        remove_route = replacement['remove_route']
        insert_route = replacement['insert_route']
        selected = replacement['selected_node']
        unselected = replacement['unselected_node']
        remove_pos = replacement['remove_pos']
        insert_pos = replacement['insert_pos']
        
        if remove_pos >= len(remove_route.sequence_of_nodes) or selected is None or unselected is None:
            return
        
        del remove_route.sequence_of_nodes[remove_pos]
        insert_route.sequence_of_nodes.insert(insert_pos + 1, unselected)
        
        self._calculate_route_cost_load(remove_route)
        self._calculate_route_cost_load(insert_route)
        self._clean_route(remove_route)
        self._clean_route(insert_route)
        self.sol.cost = sum(rt.cost for rt in self.sol.routes)

