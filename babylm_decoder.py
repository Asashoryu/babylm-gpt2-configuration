"""
BabyLM Decoder-Only Model Implementation
Based on GPT-2 architecture as described in the paper
Flexible for various text inputs and integration with Open Flamingo
"""

import torch
import torch.nn as nn
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    PreTrainedModel,
    GPT2TokenizerFast,
)
from typing import Optional, Dict, Any, Tuple
import math


class BabyLMDecoder(PreTrainedModel):
    """
    - Vocab size: 30,000
    - Max length: 1024
    - Hidden size: 768
    - Attention heads: 12
    - Layers: 12
    - Trainable params: ~131M
    """

    config_class = GPT2Config

    def __init__(self, config: Optional[GPT2Config] = None):
        if config is None:
            raise ValueError(
                "BabyLMDecoder must be initialized with a GPT2Config object. "
                "Do not instantiate this class directly. "
                "Please use the `create_babylm_decoder(tokenizer, ...)` factory function, "
                "which ensures the model config always matches the tokenizer."
            )

        super().__init__(config)
        self.transformer = GPT2LMHeadModel(config).transformer
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Tie weights between input embeddings and output layer
        self.lm_head.weight = self.transformer.wte.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Flag to control whether model should be frozen (for Open Flamingo integration)
        self._frozen = False

    def _init_weights(self, module):
        """Initialize weights following GPT-2 initialization"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def freeze(self):
        """Freeze all parameters - useful for Open Flamingo integration"""
        for param in self.parameters():
            param.requires_grad = False
        self._frozen = True

    def unfreeze(self):
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True
        self._frozen = False

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the model

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            position_ids: Position IDs [batch_size, seq_len]
            past_key_values: Cached key-value pairs for faster generation
            labels: Labels for language modeling [batch_size, seq_len]
            use_cache: Whether to use caching for generation
            output_attentions: Whether to output attention weights
            output_hidden_states: Whether to output hidden states
            return_dict: Whether to return a dict or tuple

        Returns:
            Dictionary containing loss, logits, and optionally hidden states
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Forward through transformer
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = transformer_outputs[0]

        # Compute logits
        logits = self.lm_head(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

        if not return_dict:
            output = (logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return {
            'loss': loss,
            'logits': logits,
            'past_key_values': transformer_outputs.past_key_values if use_cache else None,
            'hidden_states': transformer_outputs.hidden_states if output_hidden_states else None,
            'attentions': transformer_outputs.attentions if output_attentions else None,
        }

    def get_hidden_states(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
    ) -> torch.FloatTensor:
        """
        Extract hidden states for Open Flamingo integration

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask

        Returns:
            Final hidden states from the transformer
        """
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )
        return transformer_outputs.last_hidden_state

    def generate_text(
        self,
        input_ids: torch.LongTensor,
        max_length: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        num_return_sequences: int = 1,
    ) -> torch.LongTensor:
        """
        Generate text using the model

        Args:
            input_ids: Input token IDs to condition on
            max_length: Maximum length of generated sequence
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            num_return_sequences: Number of sequences to generate

        Returns:
            Generated token IDs
        """
        self.eval()
        with torch.no_grad():
            batch_size = input_ids.size(0)
            current_length = input_ids.size(1)

            # Expand for num_return_sequences
            if num_return_sequences > 1:
                input_ids = input_ids.repeat_interleave(num_return_sequences, dim=0)

            generated = input_ids
            past_key_values = None

            for _ in range(max_length - current_length):
                # Forward pass
                outputs = self.forward(
                    input_ids=generated[:, -1:] if past_key_values is not None else generated,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )

                logits = outputs['logits'][:, -1, :] / temperature
                past_key_values = outputs['past_key_values']

                # Apply top-k filtering
                if top_k > 0:
                    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                    logits[indices_to_remove] = float('-inf')

                # Apply nucleus (top-p) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float('-inf')

                # Sample
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # Append to generated sequence
                generated = torch.cat([generated, next_token], dim=-1)

                # Check if all sequences have generated EOS
                if (next_token == self.config.eos_token_id).all():
                    break

            return generated

    def compute_perplexity(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
    ) -> float:
        """
        Compute perplexity for a given input sequence
        Useful for BaBIEs evaluation tasks

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask

        Returns:
            Perplexity score
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
                return_dict=True,
            )
            loss = outputs['loss']
            perplexity = torch.exp(loss).item()
            return perplexity

    def get_trainable_parameters(self) -> int:
        """Return number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def print_model_info(self):
        """Print model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = self.get_trainable_parameters()

        print(f"{'='*50}")
        print(f"BabyLM Decoder Model Information")
        print(f"{'='*50}")
        print(f"Architecture: GPT-2 based")
        print(f"Vocabulary size: {self.config.vocab_size:,}")
        print(f"Max sequence length: {self.config.n_positions:,}")
        print(f"Hidden size: {self.config.n_embd:,}")
        print(f"Number of layers: {self.config.n_layer}")
        print(f"Number of attention heads: {self.config.n_head}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Frozen: {self._frozen}")
        print(f"{'='*50}")


def create_babylm_decoder(
    # --- MODIFIED ---
    # Accepting all parameters as requested
    vocab_size: int,
    max_length: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    tokenizer: GPT2TokenizerFast, # Use GPT2TokenizerFast for correct type
) -> BabyLMDecoder:
    """
    Factory function to create a BabyLM decoder with custom parameters.

    Args:
        vocab_size: Size of vocabulary (from args)
        max_length: Maximum sequence length (from args)
        hidden_size: Hidden dimension size (from args)
        num_layers: Number of transformer layers (from args)
        num_heads: Number of attention heads (from args)
        tokenizer: The tokenizer to get special token IDs from.

    Returns:
        Initialized BabyLM decoder model
    """

    config = GPT2Config(
        # Pulling from function args
        vocab_size=vocab_size,
        n_positions=max_length,
        n_embd=hidden_size,
        n_layer=num_layers,
        n_head=num_heads,

        # Pulling directly from the tokenizer for special tokens
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,

        # Standard GPT-2 defaults
        n_inner=hidden_size * 4,
        activation_function="gelu_new",
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
    )

    model = BabyLMDecoder(config)
    return model

if __name__ == "__main__":
    # Example usage
    model = create_babylm_decoder(
        vocab_size=30000,
        max_length=1024,
        hidden_size=768,
        num_layers=12,
        num_heads=12,
        tokenizer=GPT2TokenizerFast.from_pretrained("gpt2")
    )

    # Example forward pass
    batch_size = 4
    seq_len = 128
    input_ids = torch.randint(0, 30000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)

    # Forward pass
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
    print(f"\nExample forward pass:")
    print(f"Loss: {outputs['loss'].item():.4f}")
    print(f"Logits shape: {outputs['logits'].shape}")

    # Test frozen mode for Open Flamingo integration
    print(f"\nTesting frozen mode:")
    model.freeze()
    print(f"Trainable parameters after freezing: {model.get_trainable_parameters():,}")

    # Get hidden states
    hidden_states = model.get_hidden_states(input_ids, attention_mask)
    print(f"Hidden states shape: {hidden_states.shape}")
