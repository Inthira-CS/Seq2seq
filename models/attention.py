import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    """Bahdanau (Additive) Attention Mechanism"""
    
    def __init__(self, hidden_dim: int):
        super(BahdanauAttention, self).__init__()
        self.hidden_dim = hidden_dim
        
        # Attention layers
        self.W_encoder = nn.Linear(hidden_dim, hidden_dim)
        self.W_decoder = nn.Linear(hidden_dim, hidden_dim)
        self.V = nn.Linear(hidden_dim, 1)
        
    def forward(self, encoder_outputs: torch.Tensor, decoder_hidden: torch.Tensor):
        """
        Args:
            encoder_outputs: (batch_size, seq_len, hidden_dim)
            decoder_hidden: (batch_size, hidden_dim)
        Returns:
            context: (batch_size, hidden_dim)
            attention_weights: (batch_size, seq_len)
        """
        # decoder_hidden: (batch_size, hidden_dim) -> (batch_size, 1, hidden_dim)
        decoder_hidden = decoder_hidden.unsqueeze(1)
        
        # Calculate attention scores
        # (batch_size, seq_len, hidden_dim)
        encoder_transform = self.W_encoder(encoder_outputs)
        decoder_transform = self.W_decoder(decoder_hidden)
        
        # Additive attention
        scores = self.V(torch.tanh(encoder_transform + decoder_transform))
        # (batch_size, seq_len, 1) -> (batch_size, seq_len)
        scores = scores.squeeze(2)
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=1)
        
        # Calculate context vector
        # (batch_size, seq_len, 1) * (batch_size, seq_len, hidden_dim)
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
        # (batch_size, 1, hidden_dim) -> (batch_size, hidden_dim)
        context = context.squeeze(1)
        
        return context, attention_weights


class LuongAttention(nn.Module):
    """Luong (Multiplicative) Attention Mechanism"""
    
    def __init__(self, hidden_dim: int, attention_type: str = 'dot'):
        super(LuongAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention_type = attention_type
        
        if attention_type == 'general':
            self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        elif attention_type == 'concat':
            self.W = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
            self.V = nn.Linear(hidden_dim, 1, bias=False)
    
    def forward(self, encoder_outputs: torch.Tensor, decoder_hidden: torch.Tensor):
        """
        Args:
            encoder_outputs: (batch_size, seq_len, hidden_dim)
            decoder_hidden: (batch_size, hidden_dim)
        Returns:
            context: (batch_size, hidden_dim)
            attention_weights: (batch_size, seq_len)
        """
        batch_size, seq_len, hidden_dim = encoder_outputs.size()
        
        if self.attention_type == 'dot':
            # Dot product attention
            # (batch_size, hidden_dim, 1)
            decoder_hidden = decoder_hidden.unsqueeze(2)
            # (batch_size, seq_len, hidden_dim) * (batch_size, hidden_dim, 1)
            scores = torch.bmm(encoder_outputs, decoder_hidden)
            scores = scores.squeeze(2)  # (batch_size, seq_len)
            
        elif self.attention_type == 'general':
            # General attention
            decoder_hidden = decoder_hidden.unsqueeze(2)
            transformed = self.W(encoder_outputs)
            scores = torch.bmm(transformed, decoder_hidden).squeeze(2)
            
        elif self.attention_type == 'concat':
            # Concat attention
            decoder_hidden_expanded = decoder_hidden.unsqueeze(1).expand(-1, seq_len, -1)
            concat = torch.cat([encoder_outputs, decoder_hidden_expanded], dim=2)
            scores = self.V(torch.tanh(self.W(concat))).squeeze(2)
        
        # Apply softmax
        attention_weights = F.softmax(scores, dim=1)
        
        # Calculate context vector
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
        context = context.squeeze(1)
        
        return context, attention_weights