"""Seq2Seq model with attention mechanism"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .attention import BahdanauAttention, LuongAttention
except ImportError:
    from models.attention import BahdanauAttention, LuongAttention


class Encoder(nn.Module):
    """LSTM Encoder for Seq2Seq"""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super(Encoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
    def forward(self, x: torch.Tensor):
        outputs, (hidden, cell) = self.lstm(x)
        return outputs, (hidden, cell)


class Decoder(nn.Module):
    """LSTM Decoder with Attention"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 num_layers: int, dropout: float, attention_type: str = 'bahdanau'):
        super(Decoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        if attention_type == 'bahdanau':
            self.attention = BahdanauAttention(hidden_dim)
        else:
            self.attention = LuongAttention(hidden_dim, attention_type='dot')
        
        self.lstm = nn.LSTM(
            input_dim + hidden_dim,
            hidden_dim,
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
    def forward(self, x: torch.Tensor, hidden: tuple, encoder_outputs: torch.Tensor):
        decoder_hidden = hidden[0][-1]
        context, attention_weights = self.attention(encoder_outputs, decoder_hidden)
        
        context = context.unsqueeze(1)
        lstm_input = torch.cat([x, context], dim=2)
        
        lstm_output, hidden = self.lstm(lstm_input, hidden)
        
        combined = torch.cat([lstm_output.squeeze(1), context.squeeze(1)], dim=1)
        output = self.fc(combined)
        
        return output, hidden, attention_weights


class Seq2SeqAttention(nn.Module):
    """Complete Seq2Seq model with Attention"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int, dropout: float, attention_type: str = 'bahdanau'):
        super(Seq2SeqAttention, self).__init__()
        
        self.encoder = Encoder(input_dim, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(output_dim, hidden_dim, output_dim, num_layers, dropout, attention_type)
        self.output_dim = output_dim
        
    def forward(self, src: torch.Tensor, tgt: torch.Tensor, teacher_forcing_ratio: float = 0.5):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        
        encoder_outputs, hidden = self.encoder(src)
        
        decoder_input = torch.zeros(batch_size, 1, self.output_dim).to(src.device)
        
        outputs = []
        attention_weights_list = []
        
        for t in range(tgt_len):
            output, hidden, attention_weights = self.decoder(decoder_input, hidden, encoder_outputs)
            
            outputs.append(output.unsqueeze(1))
            attention_weights_list.append(attention_weights)
            
            use_teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
            if use_teacher_forcing and t < tgt_len - 1:
                decoder_input = tgt[:, t:t+1, :]
            else:
                decoder_input = output.unsqueeze(1)
        
        outputs = torch.cat(outputs, dim=1)
        
        return outputs, attention_weights_list
    
    def predict(self, src: torch.Tensor, forecast_horizon: int):
        """Generate predictions without teacher forcing"""
        self.eval()
        with torch.no_grad():
            batch_size = src.size(0)
            encoder_outputs, hidden = self.encoder(src)
            
            decoder_input = torch.zeros(batch_size, 1, self.output_dim).to(src.device)
            
            outputs = []
            attention_weights_list = []
            
            for t in range(forecast_horizon):
                output, hidden, attention_weights = self.decoder(decoder_input, hidden, encoder_outputs)
                outputs.append(output.unsqueeze(1))
                attention_weights_list.append(attention_weights)
                decoder_input = output.unsqueeze(1)
            
            outputs = torch.cat(outputs, dim=1)
            
        return outputs, attention_weights_list