import csv
import math

for chain in range(1, 5):
    with open(f"chain-{chain}.csv", "w", newline="") as output:
        output.write("# model = summary_comparison\n# method = sample\n")
        output.write("# num_samples = 256\n# num_warmup = 0\n# thin = 1\n")
        output.write(f"# id = {chain}\n# algorithm = fixed_param\n")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("lp__", "fare", "travel_time"))
        for draw in range(1, 257):
            fare = math.log(1 + (37 * draw + 17 * chain + draw * chain) % 101) / 5
            travel_time = math.sin(draw / 11) + 1.2 * chain
            writer.writerow((0, fare, travel_time))
        output.write("# Elapsed Time: 0 seconds (Warm-up)\n")
        output.write("#               1 seconds (Sampling)\n")
        output.write("#               1 seconds (Total)\n")
