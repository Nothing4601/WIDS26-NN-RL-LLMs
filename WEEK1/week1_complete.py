"""
Week 1 exercise: evolve random strings into "HELLO WORLD" with a genetic algorithm.

"""

import random

#  Settings
TARGET = "Hello World"
N = len(TARGET)
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "   # every character a string is allowed to have
POP_SIZE = 100                          # how many strings live in each generation
MUTATION_RATE = 0.005                  # chance that each character gets randomly changed
MAX_GENERATIONS = 5000                  # give up after this many generations


def random_string():
    """
    Make a brand-new random string, the same length as TARGET,
    using only characters from CHARS.

    """
    r_string = ''
    for i in range(N):

        char = random.choice(CHARS)
        r_string += char

    return r_string

def fitness(s):
    """
    Score a string: count how many positions match TARGET exactly.

    """
    score = 0
    for i in range(N):
        if s[i] == TARGET[i]: score += 1

    return score


def pick_parent(population):
    """
    Choose a parent using a "tournament":
    pick 3 random strings from the population and return the one
    with the highest fitness.

    """
    #use random.sample() as need three have to be different
    max_fitness = -1
    for p in random.sample(population,3):
        
        fit_score = fitness(p)
        if fit_score > max_fitness:
            parent = p
            max_fitness = fit_score

    return parent

def crossover(a, b):
    """
    Make a child from two parents:
    the first half of parent a + the second half of parent b.

    """
    
    return a[:N//2] + b[N//2:]


def mutate(s, rate=MUTATION_RATE):
    """
    Go through each character of s. With probability `rate`,
    replace it with a random character from CHARS; otherwise keep it.
    Return the new string.

    """
    new_s = ''
    for c in s:
        random_num = random.random() # generate float number form 0 to 1
        if random_num < rate:
            new_s += random.choice(CHARS)
        else: new_s += c

    return new_s


def main():
    """
    Run the whole genetic algorithm.

    """
    # 1) Make Population
    POPULATION = []
    for i in range(POP_SIZE):
        POPULATION.append(random_string())
    
    generation = 1
    while generation<=MAX_GENERATIONS:

    # 2) choose best string and check termination condition
        best_string = max(POPULATION,key = fitness)
        score = fitness(best_string)

        if generation%10 == 1: print(f"Gen {generation}: {best_string} ({score}/{N})")

        if score == N:
            print(f"Done! Generation {generation}: {best_string}")
            break

    # 3) build next generation
        new_pop = [best_string]
        length = 1
        while length<POP_SIZE:
            parent_1 = pick_parent(POPULATION)
            parent_2 = pick_parent(POPULATION)

            child = crossover(parent_1,parent_2) 
            child = mutate(child)
            new_pop.append(child)
            length += 1

        POPULATION = new_pop
        generation += 1

    if generation > MAX_GENERATIONS:
        print('''Reach Max Generation
Did not converge !''')


if __name__ == "__main__":
    main()