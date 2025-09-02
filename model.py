import os
import logging
import numpy as np
import pickle
from music21 import converter, instrument, note, chord, stream, tempo, meter
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

class MIDILSTMGenerator:
    """LSTM-based MIDI music generator using TensorFlow/Keras."""
    
    def __init__(self, sequence_length=100):
        """Initialize the generator with specified sequence length."""
        self.sequence_length = sequence_length
        self.model = None
        self.note_to_int = {}
        self.int_to_note = {}
        self.vocab_size = 0
        self.notes = []
        
        # Configure TensorFlow
        tf.get_logger().setLevel('ERROR')
        
    def parse_midi_files(self, file_paths):
        """Parse MIDI files and extract notes and chords."""
        notes = []
        
        for file_path in file_paths:
            logging.info(f"Parsing {file_path}")
            try:
                midi = converter.parse(file_path)
                
                # Try to get instrument parts
                instruments = instrument.partitionByInstrument(midi)
                
                if instruments:  # Multiple instruments
                    # Focus on piano or first instrument
                    for part in instruments.parts:
                        if 'Piano' in str(part.getInstrument()) or len(instruments.parts) == 1:
                            notes.extend(self._extract_notes_from_part(part))
                            break
                    else:
                        # If no piano found, use first instrument
                        notes.extend(self._extract_notes_from_part(instruments.parts[0]))
                else:  # Single instrument
                    notes.extend(self._extract_notes_from_part(midi.flat))
                        
            except Exception as e:
                logging.error(f"Error parsing {file_path}: {str(e)}")
                continue
                
        logging.info(f"Extracted {len(notes)} musical elements")
        return notes
    
    def _extract_notes_from_part(self, part):
        """Extract notes and chords from a musical part."""
        notes = []
        
        for element in part.recurse():
            if isinstance(element, note.Note):
                # Single note
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                # Chord - represent as sorted pitches joined by '.'
                chord_notes = '.'.join(str(n) for n in element.normalOrder)
                notes.append(chord_notes)
            elif isinstance(element, note.Rest):
                # Rest
                notes.append('REST')
                
        return notes
    
    def create_sequences(self, notes):
        """Create input/output sequences for training."""
        # Create mapping from notes to integers
        unique_notes = sorted(list(set(notes)))
        self.vocab_size = len(unique_notes)
        
        self.note_to_int = {note: i for i, note in enumerate(unique_notes)}
        self.int_to_note = {i: note for i, note in enumerate(unique_notes)}
        
        # Create sequences
        sequences = []
        targets = []
        
        for i in range(len(notes) - self.sequence_length):
            seq = notes[i:i + self.sequence_length]
            target = notes[i + self.sequence_length]
            
            sequences.append([self.note_to_int[note] for note in seq])
            targets.append(self.note_to_int[target])
        
        logging.info(f"Created {len(sequences)} sequences")
        logging.info(f"Vocabulary size: {self.vocab_size}")
        
        return np.array(sequences), np.array(targets)
    
    def build_model(self):
        """Build the LSTM model architecture."""
        model = Sequential([
            Embedding(self.vocab_size, 128, input_length=self.sequence_length),
            LSTM(512, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            LSTM(512, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            LSTM(512, dropout=0.3, recurrent_dropout=0.3),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(self.vocab_size, activation='softmax')
        ])
        
        optimizer = Adam(learning_rate=0.001)
        model.compile(
            loss='sparse_categorical_crossentropy',
            optimizer=optimizer,
            metrics=['accuracy']
        )
        
        logging.info("Model architecture built")
        model.summary()
        
        self.model = model
        return model
    
    def train(self, file_paths, epochs=50, batch_size=64, validation_split=0.2, callback=None):
        """Train the model on MIDI files."""
        # Parse MIDI files
        self.notes = self.parse_midi_files(file_paths)
        
        if len(self.notes) < self.sequence_length + 1:
            raise ValueError(f"Not enough notes extracted. Need at least {self.sequence_length + 1} notes.")
        
        # Create sequences
        X, y = self.create_sequences(self.notes)
        
        # Split into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=validation_split, random_state=42)
        
        # Build model
        self.build_model()
        
        # Callbacks
        callbacks = []
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Custom callback for progress tracking
        if callback:
            class ProgressCallback(tf.keras.callbacks.Callback):
                def __init__(self, custom_callback):
                    self.custom_callback = custom_callback
                    
                def on_epoch_end(self, epoch, logs=None):
                    self.custom_callback.on_epoch_end(epoch, logs or {})
            
            callbacks.append(ProgressCallback(callback))
        
        # Train the model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logging.info("Training completed")
        return history
    
    def generate_music(self, length=200, temperature=1.0, seed_sequence=None):
        """Generate new music using the trained model."""
        if self.model is None:
            raise ValueError("Model must be trained or loaded before generating music")
        
        if not self.int_to_note:
            raise ValueError("Note mappings not available")
        
        # Start with a seed sequence
        if seed_sequence is None:
            # Use a random sequence from training data
            start_index = np.random.randint(0, len(self.notes) - self.sequence_length)
            seed_sequence = self.notes[start_index:start_index + self.sequence_length]
        
        # Convert seed to integers
        sequence = [self.note_to_int[note] for note in seed_sequence]
        generated_notes = list(seed_sequence)
        
        # Generate new notes
        for _ in range(length):
            # Prepare input for prediction
            input_sequence = np.array(sequence).reshape(1, self.sequence_length)
            
            # Predict next note
            prediction = self.model.predict(input_sequence, verbose=0)[0]
            
            # Apply temperature for creativity
            prediction = np.log(prediction + 1e-8) / temperature
            prediction = np.exp(prediction) / np.sum(np.exp(prediction))
            
            # Sample from the probability distribution
            next_index = np.random.choice(len(prediction), p=prediction)
            next_note = self.int_to_note[next_index]
            
            generated_notes.append(next_note)
            
            # Update sequence for next prediction
            sequence = sequence[1:] + [next_index]
        
        logging.info(f"Generated {len(generated_notes)} notes")
        return generated_notes
    
    def notes_to_midi(self, notes, output_path):
        """Convert generated notes to MIDI file."""
        output_stream = stream.Stream()
        
        # Add tempo and time signature
        output_stream.append(tempo.MetronomeMark(number=120))
        output_stream.append(meter.TimeSignature('4/4'))
        
        for note_string in notes:
            if note_string == 'REST':
                # Add rest
                rest = note.Rest(quarterLength=0.5)
                output_stream.append(rest)
            elif '.' in note_string:
                # Chord
                chord_notes = note_string.split('.')
                try:
                    chord_pitches = []
                    for n in chord_notes:
                        pitch_obj = note.Note(n)
                        chord_pitches.append(pitch_obj.pitch)
                    
                    chord_obj = chord.Chord(chord_pitches, quarterLength=0.5)
                    output_stream.append(chord_obj)
                except:
                    # If chord creation fails, add a rest
                    output_stream.append(note.Rest(quarterLength=0.5))
            else:
                # Single note
                try:
                    note_obj = note.Note(note_string, quarterLength=0.5)
                    output_stream.append(note_obj)
                except:
                    # If note creation fails, add a rest
                    output_stream.append(note.Rest(quarterLength=0.5))
        
        # Write to MIDI file
        output_stream.write('midi', fp=output_path)
        logging.info(f"MIDI file saved to {output_path}")
    
    def save_model(self, filepath):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(filepath)
        logging.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model."""
        self.model = load_model(filepath)
        logging.info(f"Model loaded from {filepath}")
