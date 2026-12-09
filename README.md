# Introduction

This project extends our Project 08 and Project 09 hidden Markov model code with the Baum-Welch algorithm, which learns a model's starting, transition, and emission probabilities from unlabeled sequences. In Projects 08 and 09 the probabilities were given to us; here the model estimates them itself. Following Durbin et al. (1998, Chapter 3.3), each round runs the Forward-Backward algorithm on every training sequence to find the expected number of times each state, transition, and emission was used (the E-step), then divides those expected counts by their row totals to get new probabilities (the M-step). Sequences are run through Forward-Backward separately and their expected counts are pooled before a single M-step. This is a special case of the expectation-maximization (EM) algorithm (Dempster et al., 1977), and each round can only raise or keep the likelihood of the data (Baum et al., 1970).

The code is split across three files that must be downloaded together. new_classHMM.py holds the HMM class from Project 08, with two new methods: build_log_tables(), which converts the probabilities to logs, and update_parameters(), which replaces the probabilities after each M-step, checks them with validate(), and rebuilds the logs. forward_backward.py holds the forward(), backward(), and forward_backward() functions from Project 09, moved out of the notebook unchanged so they can be imported. project10.ipynb imports both files and contains the Baum-Welch functions and tests.

All calculations are done in log space to prevent underflow. A pseudocount of 0.01 is added to every expected count before dividing so that no probability becomes zero. Training stops when the score (the log-likelihood plus a pseudocount term, explained under Struggles) gains less than 10⁻⁶ in one round, or after 500 rounds. A warning is printed if the score goes down or if training does not converge, and the log-likelihood is printed every round so convergence can be followed.

All required functionality was completed. The notebook checks one Baum-Welch round against the worked example from the Module 10 lecture (the log-likelihood rises from −8.342 to −8.138), trains on the example data from the project instructions (226 rounds, from −37.4574 to −33.8114, with a plot of log-likelihood per round), and recovers a known two-state model from 100 simulated sequences of length 40 with every learned probability within 0.05 of the truth. It also tests the zero-probability trap, invalid inputs, and five random restarts; three of the five restarts reached the same best log-likelihood (−33.81) and two stopped at a lower local optimum (−35.04).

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

# Results
This section contains the results from our tests. The tests themselves are in the notebook, this section only showcases the results. Certain tests have large outputs which we only show snippets of.
Test 1: One full Baum-Welch round on the Module 10 lecture example
`log-likelihood before: -8.342  expected: -8.342
log-likelihood after: -8.138  expected: -8.138
start N: 0.616  expected: 0.616
N->D: 0.294  expected: 0.294
D->N: 0.315  expected: 0.315
N emits H: 0.664  expected: 0.664
D emits L: 0.507  expected: 0.507
Test 1 passed!`

Test 2: Expected transitions and expected counts on the Module 10 lecture example
`shape: (11, 2, 2)  expected: (11, 2, 2)
pair at positions 3 -> 4:
 [[0.24 0.17]
 [0.12 0.47]]
expected:
 [[0.24 0.17]
 [0.12 0.47]]
start counts: [0.62 0.38]  expected: [0.62 0.38]
move counts:
 [[4.06 1.69]
 [1.66 3.6 ]]
expected:
 [[4.06 1.69]
 [1.66 3.6 ]]
emission counts (columns H, L):
 [[4.2  2.12]
 [2.8  2.88]]
expected:
 [[4.2  2.12]
 [2.8  2.88]]
log-likelihood: -8.342  expected: -8.342
Test 2 passed!`

Test 3: REQUIRED training run on the project example data. This test includes a png which you can view as part of the directory.
`rounds: 226  first: -37.4574  last: -33.8114
smallest gain: 2.580979700894659e-05
learned starting: {'H': 0.004, 'L': 0.996}
learned moving: {'H': {'H': 0.017, 'L': 0.983}, 'L': {'H': 0.574, 'L': 0.426}}
learned emitting: {'H': {'A': 0.091, 'C': 0.37, 'G': 0.001, 'T': 0.538}, 'L': {'A': 0.46, 'C': 0.145, 'G': 0.394, 'T': 0.001}}`

Test 4: Parameter recovery
`Initial: 0.8 0.769
Transition to N: 0.9 0.898
Transition to D: 0.1 0.102
Emission of H: 0.9 0.911
Emission of L: 0.1 0.089
State D:
Initial: 0.2 0.231
Transition to N: 0.2 0.161
Transition to D: 0.8 0.839
Emission of H: 0.3 0.322
Emission of L: 0.7 0.678
Test 4 passed!`

Test 5: Zero trap
`round 187: log-likelihood -7.515857
Without pseudocount: 0.0
With pseudocount: 0.021659083485712795
Test 5 passed!`

Test 6: Bad input
`Correctly rejected []: sequences list is empty, please check input sequences
Correctly rejected ['']: observation sequence is empty
Correctly rejected ['HHXL']: symbols not in the alphabet: {'X'}
Test 6 passed!`

Test 7: Random restarts
`Random restart results:
Seed 0: -33.8114
Seed 1: -35.0376
Seed 2: -33.8113
Seed 3: -33.8114
Seed 4: -35.0355
Best seed: 2
Best log-likelihood: -33.81134895746171
Test 7 passed!`

# Successes
One of our biggest successes was being able to reuse most of our code from Projects 08 and 09 with minimal modifications. Separating the HMM class from the algorithms made the implementation of Baum-Welch much more manageable. Our existing Forward-Backward algorithm already returned the information needed for the E-step, allowing us to build directly on our previous work. We were also able to reproduce the expected results from the example in the Module 10 lecture, including the expected transition and emission counts, updated probabilities, and improvement in log-likelihood. This gave us confidence that the individual components of our algorithm were working correctly before testing the full implementation.

The parameter-recovery test was particularly successful. Using 100 simulated sequences of length 40, we were able to recover all of the initial, transition, and emission probabilities within 0.05 of their true values without providing the model with any hidden state labels. We also implemented a method to account for label switching when comparing the learned and true parameters. Our additional tests successfully demonstrated several important concepts discussed in lecture. We showed that pseudocounts allow the model to recover from zero probabilities and that different random initializations can lead to different final log-likelihoods. We also confirmed that invalid observation sequences are handled appropriately.

Overall, we successfully implemented a Baum-Welch algorithm that supports multiple training sequences, configurable convergence criteria, random initialization, and different numbers of hidden states and observable symbols without hardcoding the model to a particular biological example.

# Struggles
The biggest struggle was the convergence check. The project instructions say both that EM can never decrease the likelihood and that small decreases are normal noise. We trusted the proof and had our program warn on any decrease larger than 10⁻⁸ instead of ignoring it. Our first version then printed many warnings, but only in runs with a pseudocount. In the zero-trap test the log-likelihood dipped for about twenty rounds before climbing again, and one random restart (seed 4) kept dipping slightly every round and never converged in 500 rounds. Runs without a pseudocount never decreased. The explanation is that the pseudocount changes what the M-step maximizes. Adding a pseudocount r to every expected count before dividing maximizes the log-likelihood plus r times the sum of every log probability in the model, so that combined score, not the raw log-likelihood, is what EM guarantees never decreases. We added a `pseudocount_score()` function and checked the combined score for both the decrease warning and the stopping rule. After that, every test ran with no warnings and every run converged, including seed 4 (425 rounds). The raw log-likelihood is still what we record and plot.

Choosing the stopping rule also took discussion. We stop on the change in the score rather than the change in the parameters, following Durbin et al. (1998), because it is the quantity Baum-Welch is guaranteed to climb, and it is one number for the whole model instead of a separate check on every probability. A tolerance of 10⁻⁶ means the data became only about 1.000001 times more likely in one round, which is practically no improvement, while still sitting well above rounding error, so the loop can actually reach it. The limit of 500 rounds is a fallback so the loop can never run forever; our slowest converging run took 425 rounds. One limitation is that the tolerance is absolute, and the total log-likelihood grows with the amount of data, so on much larger datasets a tolerance per symbol would be fairer.

We chose a pseudocount of 0.01 because the example data is only 27 symbols, and a large pseudocount such as 1 would pull every probability toward an even split. Test 5 shows why some pseudocount is needed. A transition that starts at zero stays at exactly zero forever without one, because a zero probability gives zero expected counts, which divide back to zero. With a pseudocount of 0.01 it moved to about 0.02.

Local optima were the last struggle. Baum-Welch only climbs the nearest hill, so a converged run is not necessarily the best model. Running five random starting guesses on the example data gave two different end points, three reached −33.81 and two stopped at −35.04. Comparing several restarts and keeping the best is the simplest way we found to gain confidence in a result. The parameter-recovery test also needed care, because Baum-Welch does not know what the state names mean, and a learned model can describe the true model with the names swapped. Our `match_states()` function tries every way of pairing learned states with true states and keeps the closest one before comparing probabilities. Finally, the model trained on the three example sequences learned extreme probabilities, such as a 0.996 chance of starting in state L, which is overfitting to very little data. The same code recovered the true model closely from 4,000 simulated symbols.

# Personal Reflection
### Ildiko Polyak
Last week,I was curious to see how keeping the algorithms separate from the model would work for Baum-Welch. It shockingly worked better than I expected. The only change the HMM class needed was a way to swap in new probabilities and rebuild the logs, and `forward_backward()` already returned everything the E-step needed. Most of this project was building on code we already trusted, and the hand-checked numbers from the lecture let us confirm each piece before putting them together. What finally made sense for me was that Baum-Welch is the same count-and-divide we would do with labeled data, except every count is replaced by its expected value, so each position splits its one vote between the states instead of giving it all to one. The lecture's comparison to fitting a standard curve also helped me, since that is something I do regularly in the lab, but here no one tells you which wells are the standards.

### Selin Uenal
I was pretty sick last week and was barely functioning during Wednesday's lecture, so I was a little worried going into this project that I wouldn't fully understand the Baum-Welch algorithm. However, going back through the lecture slides, reading the resources provided, working with my group, and using Claude as a personal tutor really helped me get caught up.

Once again, I found that writing validation tests was one of the most helpful parts of the project for my understanding of the algorithm. Thinking through the expected results and why certain behaviors occurred really reinforced my understanding. I found the zero-trap and random restart tests particularly interesting because I got to see firsthand some of the limitations of Baum-Welch that we discussed in lecture. It's been really rewarding to see how our work from the previous two projects came together, and I feel like I have a much better understanding of HMMs as a whole now.

### Ahmed Salman
I was slightly worried that our codebase was not built correctly to handle Baum-Welch, but as Ildiko already pointed out, separating the algorithms from the class seriously simplified the process of extracting data from the model. Knowing that the code we built for 2 weeks is able to handle the requirements of Baum-Welch sped up the process of building the algorithm. The professors presentation last Wednesday was also very helpful in understanding the algorithm step by step. I would say I am happy with the results we came to the last 3 weeks and I would love to test this data on a real dataset. I am sure there are hidden issues that I am not aware of that we could learn that way.

# Citations

Baum, L. E., Petrie, T., Soules, G., & Weiss, N. (1970). A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains. The Annals of Mathematical Statistics, 41(1), 164–171. https://doi.org/10.1214/aoms/1177697196

Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. Journal of the Royal Statistical Society: Series B (Methodological), 39(1), 1–22. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x

Durbin, R., Eddy, S. R., Krogh, A., & Mitchison, G. (1998). Biological sequence analysis: Probabilistic models of proteins and nucleic acids. Cambridge University Press. https://doi.org/10.1017/CBO9780511790492

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. Nature, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 77(2), 257–286. https://doi.org/10.1109/5.18626


# Generative AI Appendix

Anthropic Claude AI (Opus 5.5) was used to troubleshoot errors in Test Cases.
