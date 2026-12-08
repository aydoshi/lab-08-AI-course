import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    expected_future = np.einsum("asj,j->sa", p_next, v)
    return reward + gamma * expected_future


def epsilon_greedy(q, state, epsilon, mask, rng):
    valid_actions = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return rng.choice(valid_actions)
    return valid_actions[np.argmax(q[state, valid_actions])]


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    best_next_value = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next_value
    q[state, action] += alpha * (target - q[state, action])