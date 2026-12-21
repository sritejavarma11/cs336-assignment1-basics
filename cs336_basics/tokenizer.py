import regex as re
from collections.abc import Iterable, Iterator
import json

GPT2_PAT = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

def gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))

class Tokenizer:
    def __init__(
            self,
            vocab: dict[int, bytes],
            merges: list[tuple[bytes, bytes]],
            special_tokens: list[str] | None = None,
    ):
        self.vocab: dict[int, bytes] = dict(vocab)
        self.bytes_to_id : dict[bytes, int] = {
            token_bytes : token_id for token_id, token_bytes in self.vocab.items()
        } 

        self.merges: list[tuple[bytes, bytes]] = list(merges)
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        self.special_tokens : list[str] = list(special_tokens) if special_tokens else []
        self.special_token_pattern: re.Pattern | None = None

        if self.special_tokens: 
            next_id = max(self.vocab.keys(), default = -1) + 1
            for st in self.special_tokens:
                st_bytes = st.encode("utf-8")
                if st_bytes not in self.bytes_to_id:
                    self.vocab[next_id] = st_bytes
                    self.bytes_to_id[st_bytes] = next_id
                    next_id += 1

            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            escaped = [re.escape(st) for st in sorted_specials]
            self.special_token_pattern = re.compile(f"({'|'.join(escaped)})")

    @classmethod
    def from_files(
        cls, 
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":

        gpt2_byte_decoder = {v: k for k, v in gpt2_bytes_to_unicode().items()}

        with open(vocab_filepath, encoding = "utf-8") as vocab_file:
            gpt2_vocab = json.load(vocab_file)

        vocab: dict[int, bytes] = {
            vocab_index: bytes([gpt2_byte_decoder[token] for token in vocab_item])
            for vocab_item, vocab_index in gpt2_vocab.items()
        }

        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, encoding="utf-8") as merge_file:
            for line in merge_file:
                cleaned_line = line.rstrip()
                if cleaned_line and len(cleaned_line.split(" ")) == 2:
                    token1, token2 = cleaned_line.split(" ")
                    merges.append(
                        (
                            bytes([gpt2_byte_decoder[c] for c in token1]),
                            bytes([gpt2_byte_decoder[c] for c in token2]),
                        )
                    )

        return cls(vocab=vocab, merges=merges, special_tokens = special_tokens)

    def _apply_bpe(self, token_bytes: bytes) -> list[int]:
        if len(token_bytes) <= 1:
            return [self.bytes_to_id[token_bytes]] if token_bytes else []

        tokens: list[bytes] = [bytes([b]) for b in token_bytes]

        while len(tokens) >= 2:
            best_pair: tuple[bytes, bytes] | None = None
            best_rank: float = float("inf")

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i+1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            new_tokens: list[bytes] = []
            i=0

            while i<len(tokens):
                if(i<len(tokens)-1 and (tokens[i], tokens[i+1]) == best_pair):
                    new_tokens.append(best_pair[0] + best_pair[1])
                    i+=2
                else:
                    new_tokens.append(tokens[i])
                    i+=1

            tokens = new_tokens

        return [self.bytes_to_id[token] for token in tokens]

    def encode(self, text: str) -> list[int]:
        if not text:
            return[]

        token_ids: list[int] = []

        if self.special_token_pattern is not None: 
            chunks = self.special_token_pattern.split(text)
        else:
            chunks = [text]

        for chunk in chunks:
            if not chunk:
                continue

            if chunk in self.special_tokens:
                token_ids.append(self.bytes_to_id[chunk.encode("utf-8")])
            else:
                for match in GPT2_PAT.finditer(chunk):
                    token_bytes = match.group(0).encode("utf-8")
                    token_ids.extend(self._apply_bpe(token_bytes))

        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        byte_chunks = [self.vocab[token_id] for token_id in ids]
        combined_bytes = b"".join(byte_chunks)
        return combined_bytes.decode("utf-8", errors="replace")