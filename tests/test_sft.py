import torch

from nova.sft import ConversationDataset, collate


class FakeTokenizer:
    def __init__(self):
        self.eos = 2

    def encode(self, text, out_type=int):
        return [ord(char) + 10 for char in text]

    def eos_id(self):
        return self.eos


def test_conversation_dataset_masks_user_and_system_tokens(tmp_path):
    data = tmp_path / "sft.jsonl"
    data.write_text(
        '{"messages":[{"role":"system","content":"Be concise"},'
        '{"role":"user","content":"سلام"},'
        '{"role":"assistant","content":"درود"}]}\n',
        encoding="utf-8",
    )
    dataset = ConversationDataset(data, FakeTokenizer(), seq_len=256)
    ids, labels = dataset[0]
    assert len(ids) == len(labels)
    assert any(value == -100 for value in labels)
    assert any(value != -100 for value in labels)
    assert all(target == -100 for target in labels[:len(FakeTokenizer().encode("System: Be concise\nUser: سلام\n"))])


def test_collate_pads_labels_with_ignore_index():
    batch = [([1, 2, 3], [-100, 2, 3]), ([4, 5], [-100, 5])]
    input_ids, labels = collate(batch, pad_id=0)
    assert input_ids.tolist() == [[1, 2, 3], [4, 5, 0]]
    assert labels.tolist() == [[-100, 2, 3], [-100, 5, -100]]

def test_tool_result_is_context_not_a_loss_target(tmp_path):
    data = tmp_path / "tool.jsonl"
    data.write_text(
        '{"messages":[{"role":"user","content":"Calculate 1+1"},'
        '{"role":"assistant","content":"{\\\"name\\\":\\\"calculator\\\",\\\"arguments\\\":{\\\"expression\\\":\\\"1+1\\\"}}"},'
        '{"role":"tool","content":"{\\\"result\\\":2}"},'
        '{"role":"assistant","content":"The result is 2."}]}\\n',
        encoding="utf-8",
    )
    tokenizer = FakeTokenizer()
    dataset = ConversationDataset(data, tokenizer, seq_len=512)
    ids, labels = dataset[0]
    tool_header = tokenizer.encode("Tool: ", out_type=int)
    assistant_final = tokenizer.encode("Assistant: The result is 2.", out_type=int)
    tool_header_start = ids.index(tool_header[0], ids.index(tokenizer.encode("Assistant: ", out_type=int)[0]) + 1)
    assert all(value == -100 for value in labels[tool_header_start:tool_header_start + len(tool_header)])
    assert any(value != -100 for value in labels[-len(assistant_final):])
