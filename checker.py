"""Feasibility checking functions"""

def check_feasibility(model, sol):
    return (check_cost(model, sol) and
            check_family_demands(model, sol) and
            check_route_capacity(model, sol) and
            check_customer_uniqueness(sol) and
            check_vehicles(model, sol))


def check_family_demands(model, sol):
    visited_per_family = [0] * model.num_fam
    for rt in sol.routes:
        for i in range(1, len(rt.sequence_of_nodes) - 1):
            node = rt.sequence_of_nodes[i]
            if node is None:
                print(f"None node found in route {rt.id} at position {i}")
                return False
            if node.is_depot:
                continue
            visited_per_family[node.family.id] += 1

    for i, visited_count in enumerate(visited_per_family):
        if visited_count != model.fam_req[i]:
            print(f"Family demand violation for family: {i}")
            return False
    return True


def check_route_capacity(model, sol):
    for rt in sol.routes:
        rt_load = sum(n.demand for n in rt.sequence_of_nodes if n is not None and not n.is_depot)
        if rt_load > model.capacity:
            print(f"Capacity violation in route: {rt.id}")
            return False
    return True


def check_customer_uniqueness(sol):
    customers = set()
    for rt in sol.routes:
        for i in range(1, len(rt.sequence_of_nodes) - 1):
            customer = rt.sequence_of_nodes[i]
            if customer is None:
                print(f"None customer found in route {rt.id} at position {i}")
                return False
            if customer.is_depot:
                continue
            if customer in customers:
                print(f"Customer uniqueness violation for customer: {customer.id}")
                return False
            customers.add(customer)
    return True


def check_vehicles(model, sol):
    if len(sol.routes) != model.vehicles:
        return False
    return True


def check_cost(model, sol):
    total_cost = 0.0
    for rt in sol.routes:
        rt_cost = 0.0
        for i in range(len(rt.sequence_of_nodes) - 1):
            node_a = rt.sequence_of_nodes[i]
            node_b = rt.sequence_of_nodes[i + 1]
            if node_a is None or node_b is None:
                print(f"None node found in route {rt.id} during cost check")
                return False
            rt_cost += model.cost_matrix[node_a.id][node_b.id]
        if abs(rt.cost - rt_cost) > 1e-6:
            print(f"Cost inconsistency in route: {rt.id}")
            return False
        total_cost += rt.cost
    if abs(sol.cost - total_cost) > 1e-6:
        print("Total solution cost inconsistency")
        return False
    return True

