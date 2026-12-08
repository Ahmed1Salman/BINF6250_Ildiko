# Introduction

This project extends our Project 08 and Project 09 hidden Markov model code with the Baum-Welch algorithm, which learns a model's starting, transition, and emission probabilities from unlabeled sequences. In Projects 08 and 09 the probabilities were given to us; here the model estimates them itself. Following Durbin et al. (1998, Chapter 3.3), each round runs the Forward-Backward algorithm on every training sequence to find the expected number of times each state, transition, and emission was used (the E-step), then divides those expected counts by their row totals to get new probabilities (the M-step). This is a special case of the expectation-maximization (EM) algorithm (Dempster et al., 1977), and each round can only raise or keep the likelihood of the data (Baum et al., 1970).

The code is split across three files that must be downloaded together. new_classHMM.py holds the HMM class from Project 08, with two new methods: build_log_tables(), which converts the probabilities to logs, and update_parameters(), which replaces the probabilities after each M-step, checks them with validate(), and rebuilds the logs. forward_backward.py holds the forward(), backward(), and forward_backward() functions from Project 09, moved out of the notebook unchanged so they can be imported. project10.ipynb imports both files and contains the Baum-Welch functions and tests.

All calculations are done in log space to prevent underflow. Training stops when the total log-likelihood gains less than 10⁻⁶ in one round, or after 500 rounds, and a warning is printed if training does not converge or if the log-likelihood goes down. A pseudocount of 0.01 is added to every expected count before dividing so that no probability becomes zero.

All required functionality was completed. The notebook checks one Baum-Welch round against the worked example from the Module 10 lecture (the log-likelihood rises from −8.342 to −8.138), trains on the example data from the project instructions (282 rounds, from −37.4574 to −33.8109), and recovers a known two-state model from 100 simulated sequences of length 40 with every learned probability within 0.05 of the truth. It also tests the zero-probability trap, invalid inputs, and five random restarts. Two results are worth noting. First, with a pseudocount the log-likelihood can dip slightly between rounds, which produced warnings in the zero-trap test and in one random restart. Second, one restart (seed 4) reached the 500-round limit without converging. Both are discussed under Struggles.


# Pseudocode
```
classHMM.py
__init__()   (CHANGED: steps 1-3 stay the same; step 4 now runs build_log_tables())
store init_probs, trans_probs, emit_probs
get states, state_index, and alphabet from the dictionaries
check the model with validate()
build the log tables with build_log_tables()
validate()            (unchanged; update_parameters() calls it every round)
check_observations()  (unchanged; forward() and backward() call it on every sequence)
build_log_tables()    (NEW)
update_parameters()   (NEW; called by baum_welch() after every M-step)
Viterbi methods       (unchanged; not used by Baum-Welch)

forward_backward.py  (Project 09 functions moved here unchanged, so the notebook can import them)
forward()            (returns the forward table and log P(x))
backward()           (returns the backward table and log P(x))
forward_backward()   (runs forward() and backward(); returns posterior, forward, backward, log_prob)

project10.ipynb
import HMM from classHMM
import forward() and forward_backward() from forward_backward.py

random_parameters()      (NEW; calls nothing existing)
expected_transitions()   (NEW; uses the forward and backward tables and log_prob from forward_backward(), plus the model's log_trans, log_emit, and state_index)
e_step()                 (NEW; for each sequence runs forward_backward() and expected_transitions())
m_step()                 (NEW; calls nothing existing)
baum_welch()             (NEW; runs e_step(), m_step(), then the model's update_parameters())
sample_sequences()       (NEW, for the recovery test; reads the model's init_probs, trans_probs, emit_probs)
match_states()           (NEW, for the recovery test; handles swapped state names)

test cells               (build models with HMM(); run baum_welch(); check results with forward())
```

```
# project10.ipynb

# STEP 1, INITIALIZATION
def random_parameters(states: List[str], alphabet: List[str], seed: int) -> Tuple[Dict, Dict, Dict]: 
    """Makes a random starting guess for Baum-Welch.

    Args:
        states (List[str]): the hidden states, i.e. ['N', 'D']
        alphabet (List[str]): the observable symbols, i.e. ['H', 'L']
        seed (int): fixes the randomness so the same guess can be made again

    Returns:
        Tuple[Dict, Dict, Dict]: starting, moving, and emitting probabilities,
            in the same dictionary shape as the example data

    Examples:
        >>> init_guess, trans_guess, emit_guess = random_parameters(['N', 'D'], ['H', 'L'], 1)
        >>> np.isclose(sum(init_guess.values()), 1)
        True
    """
    make a random number generator from the seed
    draw one random row of starting probabilities, one per state, that adds up to 1 (Dirichlet)
    for each from_state, draw one random row of moving probabilities, one per to_state, that adds up to 1
    for each state, draw one random row of emitting probabilities, one per symbol, that adds up to 1
    build init_guess as {state: probability}
    build trans_guess as {from_state: {to_state: probability}}
    build emit_guess as {state: {symbol: probability}}
    return init_guess, trans_guess, emit_guess


# STEP 2, EXPECTATION (E)
def expected_transitions(hmm: HMM, observations: str, fb_result: Dict) -> np.ndarray:  
    """Finds the chance of every move between each pair of neighboring positions (Durbin eq. 3.19).

    Args:
        hmm (HMM): the current model
        observations (str): one sequence, i.e. "GGCACTGAA"
        fb_result (Dict): what forward_backward() returned for this sequence

    Returns:
        np.ndarray: one table per neighboring pair, shape (positions - 1, states, states);
            row = state moved from, column = state moved to

    Examples:
        lecture model, sequence "HHLLLHLHHHLH", the pair at positions 3 -> 4 (rows N, D; columns N, D):
        [[0.24 0.17]
         [0.12 0.47]]
    """
    get the forward table, the backward table, and log P(x) from fb_result
    make an empty holder with one table per neighboring pair (a sequence of length N has N - 1 pairs)
    for each position from the first to the second-to-last:
        get next_symbol, the symbol at the next position
        for each from_state:
            for each to_state:
                add up, in log space:
                    the forward value of from_state at this position
                    + the log probability of moving from from_state to to_state
                    + the log probability that to_state emits next_symbol
                    + the backward value of to_state at the next position
                    - log P(x)
                turn the result back out of log space and store it in the holder
    check that each pair's table adds up to 1
    check that adding each row across to_states gives that position's posterior for from_state
    return the holder


def e_step(hmm: HMM, sequences: List[str]) -> Tuple[Dict[str, np.ndarray], float]:   
    """Runs every sequence through forward_backward() and pools the expected counts (Durbin eq. 3.20, 3.21).

    Args:
        hmm (HMM): the current model
        sequences (List[str]): the training sequences

    Returns:
        Tuple[Dict, float]: start_counts, move_counts (A), and emission_counts (E) in one dictionary,
            and the total log-likelihood of all sequences

    Examples:
        lecture model, sequences ["HHLLLHLHHHLH"]:
        start_counts:    N 0.62, D 0.38
        move_counts:     N->N 4.06, N->D 1.69, D->N 1.66, D->D 3.60
        emission_counts: N emits H 4.20, N emits L 2.12, D emits H 2.80, D emits L 2.88
        total log-likelihood: -8.342
    """
    stop with an error if the list of sequences is empty
    make start_counts with one box per state, all 0
    make move_counts with one box per from_state and to_state, all 0
    make emission_counts with one box per state and symbol, all 0
    set total_log_likelihood to 0
    for each sequence (each one on its own; never join sequences together):
        run forward_backward() to get the posterior, the two tables, and log P(x)
        run expected_transitions() to get the move chances
        add the posterior at the first position to start_counts
        add the move chances, summed over all pairs, to move_counts
        for each position, add that position's posterior to emission_counts under the symbol seen there
        add this sequence's log P(x) to total_log_likelihood (independent sequences: logs add)
    return the three counts and total_log_likelihood


# STEP 3, MAXIMIZATION (M)
def m_step(counts: Dict[str, np.ndarray], hmm: HMM, pseudocount: float) -> Tuple[Dict, Dict, Dict]:
    """Turns expected counts into new probabilities by dividing each row by its total (Durbin eq. 3.18).

    Args:
        counts (Dict[str, np.ndarray]): "start", "move", and "emission" counts from e_step()
        hmm (HMM): the current model (used for the order of the states and the alphabet)
        pseudocount (float): small made-up count added to every box before dividing

    Returns:
        Tuple[Dict, Dict, Dict]: new starting, moving, and emitting probabilities

    Examples:
        lecture counts, pseudocount 0:
        start N 0.616, N->N 0.706, N->D 0.294, D->N 0.315, D->D 0.685,
        N emits H 0.664, D emits L 0.507
    """
    add the pseudocount to every box of start_counts, move_counts, and emission_counts
    new starting probabilities: each state's start count divided by the total of all start counts
    new moving probabilities: for each from_state, each box divided by that from_state's row total
    new emitting probabilities: for each state, each box divided by that state's row total
    put the three results back into the same dictionary shapes the HMM uses
    return the new starting, moving, and emitting probabilities

# STEP 4, ITERATION AND CONVERGENCE 
def baum_welch(hmm: HMM, sequences: List[str], pseudocount: float = PSEUDOCOUNT,
               tolerance: float = CONVERGENCE_TOLERANCE,
               max_iterations: int = MAX_ITERATIONS) -> List[float]:   
    """Trains the model on unlabeled sequences until the log-likelihood stops rising.

    Args:
        hmm (HMM): the model to train; its current probabilities are the starting guess
        sequences (List[str]): the training sequences
        pseudocount (float): passed to m_step()
        tolerance (float): stop when the log-likelihood gains less than this in one round
        max_iterations (int): stop after this many rounds no matter what

    Returns:
        List[float]: the total log-likelihood from every round (for the table and plot);
            the trained probabilities are stored in hmm itself
    """
    make an empty list called history
    repeat up to max_iterations times:
        run e_step() to get the expected counts and total_log_likelihood
        add total_log_likelihood to history and print the round number with it
        if this is not the first round:
            gain = this round's log-likelihood minus last round's
            if gain is more negative than DECREASE_ALLOWANCE, warn that the log-likelihood went down
            if gain is smaller than tolerance, stop repeating (converged)
        run m_step() to get new probabilities
        put them into the model with update_parameters()
    if the loop used up all max_iterations rounds without converging, warn that it did not converge
    return history


# TOOLS FOR THE PARAMETER-RECOVERY TEST 
def sample_sequences(hmm: HMM, num_sequences: int, length: int, seed: int) -> List[str]:  
    """Generates sequences from a model whose probabilities we know.

    Args:
        hmm (HMM): the true model
        num_sequences (int): how many sequences to make
        length (int): how many symbols in each sequence
        seed (int): fixes the randomness

    Returns:
        List[str]: the generated sequences (the hidden states are thrown away)
    """
     make a random number generator from the seed
     for each sequence:
        pick a starting state using the starting probabilities
        for each position:
            pick a symbol using the current state's emitting probabilities
            pick the next state using the current state's moving probabilities
        join the symbols into one string and add it to the list
    return the list


def match_states(learned: HMM, true: HMM) -> Dict[str, str]:   
    """Finds which learned state corresponds to which true state, since names can come out swapped.

    Args:
        learned (HMM): the model after training
        true (HMM): the model the sequences came from

    Returns:
        Dict[str, str]: {true_state: learned_state}
    """
    for every possible way of pairing true states with learned states (itertools permutations):
        add up how far apart the emitting probabilities are under that pairing
    keep the pairing with the smallest total difference
    return that pairing
```


# Successes


# Struggles


# Personal Reflection
### Ildiko Polyak


### Selin Uenal


### Ahmed Salman


# Citations

Baum, L. E., Petrie, T., Soules, G., & Weiss, N. (1970). A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains. The Annals of Mathematical Statistics, 41(1), 164–171. https://doi.org/10.1214/aoms/1177697196

Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. Journal of the Royal Statistical Society: Series B (Methodological), 39(1), 1–22. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x

Durbin, R., Eddy, S. R., Krogh, A., & Mitchison, G. (1998). Biological sequence analysis: Probabilistic models of proteins and nucleic acids. Cambridge University Press. https://doi.org/10.1017/CBO9780511790492

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. Nature, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 77(2), 257–286. https://doi.org/10.1109/5.18626


# Generative AI Appendix

