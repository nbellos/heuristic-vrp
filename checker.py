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
            visited_per_family[rt.sequence_of_nodes[i].family.id] += 1

    for i, visited_count in enumerate(visited_per_family):
        if visited_count != model.fam_req[i]:
            print(f"Family demand violation for family: {i}")
            return False
    return True


def check_route_capacity(model, sol):
    for rt in sol.routes:
        rt_load = sum(n.demand for n in rt.sequence_of_nodes)
        if rt_load > model.capacity:
            print(f"Capacity violation in route: {rt.id}")
            return False
    return True


def check_customer_uniqueness(sol):
    customers = set()
    for rt in sol.routes:
        for i in range(1, len(rt.sequence_of_nodes) - 1):
            customer = rt.sequence_of_nodes[i]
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
            rt_cost += model.cost_matrix[rt.sequence_of_nodes[i].id][rt.sequence_of_nodes[i + 1].id]
        if abs(rt.cost - rt_cost) > 1e-6:
            print(f"Cost inconsistency in route: {rt.id}")
            return False
        total_cost += rt.cost
    if abs(sol.cost - total_cost) > 1e-6:
        print("Total solution cost inconsistency")
        return False
    return True

