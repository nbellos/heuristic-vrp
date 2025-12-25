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
        """Build baseline solution: selection → packing → routing"""
        self.sol = Solution()
        
        # Step A: Selection - pick nodes closest to depot for each family
        selected_nodes = self._select_nodes_by_proximity()
        
        # Step B: Packing - Best-Fit Decreasing into exactly 13 vehicles
        route_assignments = self._pack_nodes_best_fit(selected_nodes)
        
        # Step C: Routing - Nearest Neighbor within each route
        self._route_nodes(route_assignments)
        
        # Calculate total cost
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
                # Success - verify all routes have load > 0 (this instance requires it)
                assert all(load > 0 for load in route_loads), "All routes must have load > 0"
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
    
    def _calculate_route_cost_load(self, route):
        """Calculate and update route cost and load"""
        route.cost = 0.0
        route.load = 0.0
        
        for i in range(len(route.sequence_of_nodes) - 1):
            node_a = route.sequence_of_nodes[i]
            node_b = route.sequence_of_nodes[i + 1]
            route.cost += self.model.cost_matrix[node_a.id][node_b.id]
            route.load += node_a.demand
    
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
        B = origin_rt.sequence_of_nodes[rm.originNodePosition]
        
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
        b1 = rt1.sequence_of_nodes[sm.positionOfFirstNode]
        b2 = rt2.sequence_of_nodes[sm.positionOfSecondNode]
        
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
            segment = rt1.sequence_of_nodes[top.positionOfFirstNode + 1:top.positionOfSecondNode + 1]
            rt1.sequence_of_nodes[top.positionOfFirstNode + 1:top.positionOfSecondNode + 1] = list(reversed(segment))
            # Recalculate cost (load stays same)
            old_cost = rt1.cost
            self._calculate_route_cost_load(rt1)
            self.sol.cost += rt1.cost - old_cost
        else:
            # Swap segments between routes
            # Get segments (including depot at end)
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
        """Try replacing selected nodes with unselected nodes from the same family"""
        improved = True
        iterations = 0
        max_iterations = 50
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            
            # For each family
            for family in self.model.families:
                # Get selected nodes in this family (nodes currently in solution)
                selected_in_family = []
                selected_positions = {}  # node_id -> (route, position)
                
                for route in self.sol.routes:
                    for pos in range(len(route.sequence_of_nodes)):
                        node = route.sequence_of_nodes[pos]
                        if not node.is_depot and node.family.id == family.id:
                            selected_in_family.append(node)
                            selected_positions[node.id] = (route, pos)
                
                # Get unselected nodes (all nodes in family minus selected)
                selected_ids = {n.id for n in selected_in_family}
                unselected_in_family = [n for n in family.nodes if n.id not in selected_ids]
                
                if not unselected_in_family or not selected_in_family:
                    continue
                
                # Try replacing each selected node with each unselected node
                best_replacement = None
                best_cost_improvement = 0.0
                
                for selected_node in selected_in_family:
                    if selected_node.id not in selected_positions:
                        continue
                    
                    selected_route, selected_pos = selected_positions[selected_node.id]
                    
                    # Try each unselected node
                    for unselected_node in unselected_in_family:
                        # Same demand, so capacity is fine
                        # Calculate cost change: remove selected, insert unselected at best position
                        
                        # Cost to remove selected node
                        if selected_pos > 0 and selected_pos < len(selected_route.sequence_of_nodes) - 1:
                            prev_node = selected_route.sequence_of_nodes[selected_pos - 1]
                            next_node = selected_route.sequence_of_nodes[selected_pos + 1]
                            cost_removed = (self.model.cost_matrix[prev_node.id][selected_node.id] + 
                                          self.model.cost_matrix[selected_node.id][next_node.id] - 
                                          self.model.cost_matrix[prev_node.id][next_node.id])
                        else:
                            continue
                        
                        # Find best insertion position for unselected node (after removal)
                        best_insert_pos = None
                        best_insert_cost = float('inf')
                        
                        # Consider all positions except the removal position
                        for insert_pos in range(len(selected_route.sequence_of_nodes) - 1):
                            if insert_pos == selected_pos - 1:
                                # Insert right after prev_node (where selected was)
                                ins_prev = prev_node
                                ins_next = next_node
                            elif insert_pos == selected_pos:
                                # Skip - this is where selected is
                                continue
                            else:
                                # Normal insertion
                                ins_prev = selected_route.sequence_of_nodes[insert_pos]
                                ins_next = selected_route.sequence_of_nodes[insert_pos + 1]
                            
                            insert_cost = (self.model.cost_matrix[ins_prev.id][unselected_node.id] + 
                                         self.model.cost_matrix[unselected_node.id][ins_next.id] - 
                                         self.model.cost_matrix[ins_prev.id][ins_next.id])
                            if insert_cost < best_insert_cost:
                                best_insert_cost = insert_cost
                                best_insert_pos = insert_pos
                        
                        if best_insert_pos is None:
                            continue
                        
                        # Total cost change
                        cost_change = best_insert_cost - cost_removed
                        
                        if cost_change < best_cost_improvement:
                            best_cost_improvement = cost_change
                            best_replacement = {
                                'selected_node': selected_node,
                                'unselected_node': unselected_node,
                                'route': selected_route,
                                'remove_pos': selected_pos,
                                'insert_pos': best_insert_pos
                            }
                
                # Apply best replacement if it improves
                if best_replacement and best_cost_improvement < -1e-6:
                    self._apply_same_family_replacement(best_replacement)
                    improved = True
                    break  # Restart from beginning after improvement
        
        # Enforce cost consistency after all replacements
        self.sol.cost = sum(rt.cost for rt in self.sol.routes)
    
    def _apply_same_family_replacement(self, replacement):
        """Apply same-family replacement"""
        route = replacement['route']
        selected = replacement['selected_node']
        unselected = replacement['unselected_node']
        remove_pos = replacement['remove_pos']
        insert_pos = replacement['insert_pos']
        
        # Store old cost
        old_cost = route.cost
        
        # Remove selected node
        del route.sequence_of_nodes[remove_pos]
        
        # Adjust insert position if needed
        if insert_pos > remove_pos:
            insert_pos -= 1
        
        # Insert unselected node
        route.sequence_of_nodes.insert(insert_pos + 1, unselected)
        
        # Recalculate route cost (load stays same since same demand)
        self._calculate_route_cost_load(route)
        
        # Update solution cost
        self.sol.cost += route.cost - old_cost

