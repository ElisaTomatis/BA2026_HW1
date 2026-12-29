import hexaly.optimizer
import sys
import math
import numpy as np
import argparse


def read_row(file):
    file.readline()
    return [int(elem) for elem in file.readline().split()]

def read_synt_data(filename):
    with open(filename) as f:
        n_items, n_orders, n_machines = read_row(f)
        item_quant = read_row(f)
        item_duration = read_row(f)
        due_dates = read_row(f)
        setup_mat = read_row(f)
        setup_mat = np.array(setup_mat).reshape(n_items, n_items)
        weight = read_row(f)
        order_item = [item for item in range(n_items) for _ in range(item_quant[item])]
        f.close()
    return n_items, n_orders, n_machines, item_quant, item_duration, due_dates, setup_mat, weight, order_item


def write_data(filename, data):
    (n_items, n_orders, n_machines, item_quant, item_duration,
     due_dates, setup_mat, weight, order_item) = data

    # Raggruppa gli ordini per item, mantenendo allineati due date e pesi
    perm = np.argsort(order_item, kind="stable")
    due_dates = [due_dates[i] for i in perm]
    weight = [weight[i] for i in perm]

    sezioni = [
        ("N items - N orders - N machines", [n_items, n_orders, n_machines]),
        ("Quantity per item", item_quant),
        ("Prod Time", item_duration),
        ("Due dates", due_dates),
        ("Setup Times", np.asarray(setup_mat).flatten()),  # per righe
        ("Priority", weight),
    ]

    with open(filename, "w") as f:
        for titolo, valori in sezioni:
            f.write(titolo + "\n")
            f.write(" ".join(str(v) for v in valori) + "\n")



def generate_data(dim):
    if dim == "s":
        n_machines = rng.integers(2, 4, endpoint=True)
        n_items = rng.integers(5, 10, endpoint=True)
        n_orders = rng.integers(30, 40, endpoint=True)
    elif dim == "m":
        n_machines = rng.integers(3, 5, endpoint=True)
        n_items = rng.integers(10, 15, endpoint=True)
        n_orders = rng.integers(60, 80, endpoint=True)
    else:
        n_machines = rng.integers(5, 7, endpoint=True)
        n_items = rng.integers(15, 20, endpoint=True)
        n_orders = rng.integers(90, 130, endpoint=True)

    item_duration = [rng.integers(8, 20, endpoint=True) for _ in range(n_items)]
    weight = [rng.integers(1, 10, endpoint=True) for order in range(n_orders)]
    order_item = [rng.integers(0, n_items-1, endpoint=True) for _ in range(n_orders)]
    item_quant = [order_item.count(item) for item in range(n_items)]
    setup_mat = rng.integers(4, 8, size=(n_items, n_items), endpoint=True) # Satisfies triangular disequality
    np.fill_diagonal(setup_mat, 0)
    if not check_triangle_inequality(setup_mat):
        raise ValueError("Setup matrix does not respect the triangular disequality property")
    print(setup_mat)
    rho = 0.8
    tau = 0.2
    P = n_orders/n_machines * (min(item_duration) + np.min(setup_mat + np.diag([2*np.max(setup_mat) for _ in range(n_items)])))
    due_dates = [rng.integers(math.floor(P*(1-tau-rho/2)), math.ceil(P*(1-tau+rho/2)), endpoint=True) for _ in range(n_orders)]

    return n_items, n_orders, n_machines, item_quant, item_duration, due_dates, setup_mat, weight, order_item


def check_triangle_inequality(S: np.ndarray, tol: float = 1e-9) -> bool:
    """Verifica che s[i, l] + s[l, j] >= s[i, j] per ogni terna (i, l, j)."""
    S = np.asarray(S)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("Setup matrix must be a 2D matrix.")

    n = S.shape[0]
    for l in range(n):
        if not np.all(S <= S[:, l:l+1] + S[l:l+1, :] + tol):
            return False
    return True


def solve_single_obj_model(obj_type, dim, filename):

    n_items, n_orders, n_machines, item_quant, item_duration, due_dates, setup_mat, weight, order_item = read_synt_data(filename)
    
    with hexaly.optimizer.HexalyOptimizer() as optimizer:
        # Declare the optimization model
        model = optimizer.model

        # List decisions: machine_seq[k] represents the tasks assigned to machine k
        machine_seq = [model.list(n_orders) for _ in range(n_machines)]

        # Each task must be scheduled on exactly one machine
        model.constraint(model.partition(machine_seq))    # da 0 a n_orders-1

        # Create an array and a lambda function to retrieve the tasks' duration
        duration = model.array(item_duration)

        # Objective function
        item = model.array(order_item)
        setup = model.array(setup_mat)
        due = model.array(due_dates)
        weight = model.array(weight)
        total_setups = 0
        total_weight_tardiness = 0

        for m in range(n_machines):
            machine = machine_seq[m]
            n_items_machine = model.count(machine)

            # Compute setup times
            setup_lambda = model.lambda_function(lambda i: setup[item[machine[i-1]]][item[machine[i]]])
            setups = model.sum(model.range(1, n_items_machine), setup_lambda) # Return total setup time for machine m
            total_setups += setups

            # Compute processing time
            processing_lambda = model.lambda_function(lambda i, old: old + 
                                            model.iif(i == 0, 0, 
                                                        setup[item[machine[i-1]]][item[machine[i]]]) 
                                                        + duration[item[machine[i]]])
            processing_time = model.array(model.range(0, n_items_machine), processing_lambda, 0)

            due_lambda = model.lambda_function(lambda i: due[machine[i]])
            due_time = model.array(model.range(0, n_items_machine), due_lambda)

            # Compute weighted tardiness
            weight_tardiness_lambda = model.lambda_function(lambda i: weight[machine[i]] * model.max(0, processing_time[i] - due_time[i]))
            weight_tardiness = model.array(model.range(0, n_items_machine), weight_tardiness_lambda)
            total_weight_tardiness += model.sum(weight_tardiness)

        if obj_type == "setups":
            obj = total_setups
            model.minimize(obj)
        elif obj_type == "tardiness":
            obj = total_weight_tardiness
            model.minimize(obj)
        else:
            ValueError("No valid obj_type")

        model.close()

        # Parametrize the optimizer
        optimizer.param.time_limit = 20

        optimizer.solve()

        return obj.value

        

def solve_multi_obj_model(alpha, T, S, dim, filename):

    n_items, n_orders, n_machines, item_quant, item_duration, due_dates, setup_mat, weight, order_item = read_synt_data(filename)

    with hexaly.optimizer.HexalyOptimizer() as optimizer:
        # Declare the optimization model
        model = optimizer.model

        # List decisions: machine_seq[k] represents the tasks assigned to machine k
        machine_seq = [model.list(n_orders) for _ in range(n_machines)]

        # Each task must be scheduled on exactly one machine
        model.constraint(model.partition(machine_seq))    # da 0 a n_orders-1

        # Create an array and a lambda function to retrieve the tasks' duration
        duration = model.array(item_duration)

        # Objective function
        item = model.array(order_item)
        setup = model.array(setup_mat)
        due = model.array(due_dates)
        weight = model.array(weight)
        total_setups = 0
        total_weight_tardiness = 0

        for m in range(n_machines):
            machine = machine_seq[m]
            n_items_machine = model.count(machine)

            # Compute setup times
            setup_lambda = model.lambda_function(lambda i: setup[item[machine[i-1]]][item[machine[i]]])
            setups = model.sum(model.range(1, n_items_machine), setup_lambda) # Return total setup time for machine m
            total_setups += setups

            # Compute processing time
            processing_lambda = model.lambda_function(lambda i, old: old + 
                                            model.iif(i == 0, 0, 
                                                        setup[item[machine[i-1]]][item[machine[i]]]) 
                                                        + duration[item[machine[i]]])
            processing_time = model.array(model.range(0, n_items_machine), processing_lambda, 0)

            due_lambda = model.lambda_function(lambda i: due[machine[i]])
            due_time = model.array(model.range(0, n_items_machine), due_lambda)

            # Compute weighted tardiness
            weight_tardiness_lambda = model.lambda_function(lambda i: weight[machine[i]] * model.max(0, processing_time[i] - due_time[i]))
            weight_tardiness = model.array(model.range(0, n_items_machine), weight_tardiness_lambda)
            total_weight_tardiness += model.sum(weight_tardiness)

        obj = alpha * total_weight_tardiness/max(1, T) + (1-alpha) * total_setups/max(1, S)
        model.minimize(obj)

        model.close()
        
        # Parametrize the optimizer
        optimizer.param.time_limit = 20

        optimizer.solve()

        return obj.value, total_weight_tardiness.value, total_setups.value, [list(machine_seq[m].value) for m in range(n_machines)]



def main():
    global rng
    SEED = 42
    rng = np.random.default_rng(SEED)

    parser = argparse.ArgumentParser(description="Random Data Gen")
    parser.add_argument("--data_type", choices=["synt", "rand"], help="syntetic or random data")
    args = parser.parse_args()
    data_type = args.data_type
    
    if data_type == "synt":
        filename = "SyntData.txt"
    else:
        filename = "RandomData.txt"
        data = generate_data('l')
        write_data(filename, data)

    T = solve_single_obj_model("tardiness", 'l', filename)
    S = solve_single_obj_model("setups", 'l', filename)
    alpha = 0.5
    [obj, tard, setup, seq] = solve_multi_obj_model(alpha, T, S, 'l', filename)
    
    # Write the solution in a file
    with open('results.txt', 'w') as f:
        f.write("Weighted Tardiness: {}".format(tard))
        f.write("\n")
        f.write("Setup Times: {}".format(setup))
        f.write("\n")
        f.write("Multiobjective: {}".format(obj))
        f.write("\n")
        for m in range(len(seq)):
            f.write("Machine {}: {} ".format(m, seq[m]))
            f.write("\n")
        f.close()

if __name__ == "__main__":
    main()