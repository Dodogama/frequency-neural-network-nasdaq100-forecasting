import torch
import torch.nn as nn

class Encoder(nn.Module):
    """
    Encoder module: Processes the input sequence and returns a context vector.
    """
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.1):
        super(Encoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        _, (hidden, cell) = self.lstm(x)
        # hidden, cell shapes: (num_layers, batch_size, hidden_dim)
        return hidden, cell

class Decoder(nn.Module):
    """
    Decoder module: Generates the output sequence from the context vector.
    """
    def __init__(self, output_dim, hidden_dim, num_layers=2, dropout=0.1):
        super(Decoder, self).__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        # The decoder's input_dim is the same as the output_dim, as we feed the previous prediction back in.
        self.lstm = nn.LSTM(output_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, hidden, cell):
        # x shape: (batch_size, 1, output_dim) - we process one time step at a time
        output, (hidden, cell) = self.lstm(x, (hidden, cell))
        # output shape: (batch_size, 1, hidden_dim)
        prediction = self.fc(output)
        # prediction shape: (batch_size, 1, output_dim)
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    """
    Seq2Seq model combining the Encoder and Decoder.
    """
    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, target_len):
        # src shape: (batch_size, src_len, input_dim)
        batch_size = src.shape[0]
        input_dim = self.decoder.output_dim
        
        # Tensor to store decoder outputs
        outputs = torch.zeros(batch_size, target_len, input_dim).to(self.device)

        # Encode the source sequence to get the context vector (hidden and cell states)
        hidden, cell = self.encoder(src)

        # The first input to the decoder is the last observed value from the source sequence
        decoder_input = src[:, -1, :].unsqueeze(1) # Shape: (batch_size, 1, input_dim)

        # Generate the output sequence one step at a time
        for t in range(target_len):
            decoder_output, hidden, cell = self.decoder(decoder_input, hidden, cell)
            outputs[:, t, :] = decoder_output.squeeze(1)
            # The next input to the decoder is its own previous output
            decoder_input = decoder_output

        return outputs
