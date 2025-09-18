# text_decoder.py
import torch
import torch.nn as nn

class ReportDecoder(nn.Module):
    """
    LSTM-based decoder that generates text reports from image features.
    """

    def __init__(self, img_dim, hidden_dim, vocab_size, embedding_dim=300, max_len=100):
        super(ReportDecoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.max_len = max_len

        # Project image features into hidden state
        self.init_fc = nn.Linear(img_dim, hidden_dim)

        # Word embeddings
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # LSTM for sequence generation
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)

        # Final layer to predict next token
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, img_feats, captions):
        """
        Training forward pass with teacher forcing.
        img_feats: [batch, img_dim]
        captions: [batch, seq_len] (tokenized ground-truth captions)
        """
        batch_size = img_feats.size(0)

        # Initialize hidden state from image features
        h0 = torch.tanh(self.init_fc(img_feats)).unsqueeze(0)  # [1, batch, hidden_dim]
        c0 = torch.zeros_like(h0)  # start with zero cell state

        # Embed ground-truth captions
        embeds = self.embedding(captions)  # [batch, seq_len, embed_dim]

        # Run through LSTM
        outputs, _ = self.lstm(embeds, (h0, c0))  # [batch, seq_len, hidden_dim]

        # Predict vocabulary distribution
        logits = self.fc_out(outputs)  # [batch, seq_len, vocab_size]

        return logits

    def generate(self, img_feats, sos_token, eos_token, max_len=None, beam_search=False, beam_size=3):
        """
        Inference method: generates text reports from image features.
        """
        if max_len is None:
            max_len = self.max_len

        batch_size = img_feats.size(0)

        # Initialize hidden state
        h0 = torch.tanh(self.init_fc(img_feats)).unsqueeze(0)  # [1, batch, hidden_dim]
        c0 = torch.zeros_like(h0)

        # Start with <SOS>
        inputs = torch.tensor([[sos_token]] * batch_size, device=img_feats.device)

        generated = []
        hidden = (h0, c0)

        for _ in range(max_len):
            embeds = self.embedding(inputs)  # [batch, 1, embed_dim]
            output, hidden = self.lstm(embeds, hidden)  # [batch, 1, hidden_dim]
            logits = self.fc_out(output.squeeze(1))  # [batch, vocab_size]
            next_word = torch.argmax(logits, dim=1).unsqueeze(1)  # greedy decode

            generated.append(next_word)

            inputs = next_word  # feed next word back in

            if (next_word == eos_token).all():
                break

        generated = torch.cat(generated, dim=1)  # [batch, seq_len]
        return generated
