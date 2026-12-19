from collections import Counter, defaultdict
import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def train_bpe(
    input_path : str, 
    vocab_size : int, 
    special_tokens : list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    vocab : dict[int, bytes] = {}
    for i in range(256):
        vocab[i] = bytes([i])

    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read() 

    if special_tokens: 
        escaped = [re.escape(token) for token in special_tokens]
        chunks = re.split("|".join(escaped), text)
    else:
        chunks = [text]

    word_counts : Counter[tuple[bytes, ...]] = Counter()
    for chunk in chunks:
        for match in re.finditer(PAT, chunk):
            token_bytes = match.group().encode("utf-8")
            word = tuple(bytes([byte]) for byte in token_bytes)
            word_counts[word] += 1

    words = list(word_counts.keys())
    freqs = list(word_counts.values())

    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    pair_to_words: dict[tuple[bytes, bytes], set[int]] = defaultdict(set)

    for idx, word in enumerate(words):
        freq = freqs[idx]
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_counts[pair] += freq
            pair_to_words[pair].add(idx)

    merges: list[tuple[bytes, bytes]] = []

    while len(vocab) < vocab_size:
        if not pair_counts:
            break

        best_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
        new_token = best_pair[0] + best_pair[1]

        vocab[len(vocab)] = new_token
        merges.append(best_pair)

        affected_indices = pair_to_words.pop(best_pair, set())
        for idx in affected_indices:
            old_word = words[idx]
            freq = freqs[idx]

            for i in range(len(old_word) - 1):
                pair = (old_word[i], old_word[i + 1])
                pair_counts[pair] -= freq
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
                if pair in pair_to_words:
                    pair_to_words[pair].discard(idx)

            new_word = []
            i = 0
            while i < len(old_word):
                if i < len(old_word) - 1 and (old_word[i], old_word[i + 1]) == best_pair:
                    new_word.append(new_token)
                    i += 2
                else:
                    new_word.append(old_word[i])
                    i += 1
            new_word_tuple = tuple(new_word)
            words[idx] = new_word_tuple

            for i in range(len(new_word_tuple) - 1):
                pair = (new_word_tuple[i], new_word_tuple[i + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(idx)

    return vocab, merges
