import os
import logging
import json
import pickle
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file, session
from werkzeug.utils import secure_filename
from werkzeug.middleware.proxy_fix import ProxyFix
import threading
import time
from model import MIDILSTMGenerator

# Configure logging
logging.basicConfig(level=logging.DEBUG)

# Create the Flask app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key-change-in-production")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

# Configuration
UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'models'
GENERATED_FOLDER = 'generated'
ALLOWED_EXTENSIONS = {'mid', 'midi'}

# Create directories if they don't exist
for folder in [UPLOAD_FOLDER, MODEL_FOLDER, GENERATED_FOLDER]:
    os.makedirs(folder, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MODEL_FOLDER'] = MODEL_FOLDER
app.config['GENERATED_FOLDER'] = GENERATED_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

# Global variables for training status
training_status = {
    'is_training': False,
    'progress': 0,
    'current_epoch': 0,
    'total_epochs': 0,
    'loss': 0,
    'message': ''
}

def allowed_file(filename):
    """Check if uploaded file has allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Main page showing uploaded files and available models."""
    uploaded_files = []
    if os.path.exists(UPLOAD_FOLDER):
        uploaded_files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
    
    available_models = []
    if os.path.exists(MODEL_FOLDER):
        available_models = [f for f in os.listdir(MODEL_FOLDER) if f.endswith('.h5')]
    
    generated_files = []
    if os.path.exists(GENERATED_FOLDER):
        generated_files = [f for f in os.listdir(GENERATED_FOLDER) if f.endswith('.mid')]
    
    return render_template('index.html', 
                         uploaded_files=uploaded_files,
                         available_models=available_models,
                         generated_files=generated_files)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle MIDI file upload."""
    if 'file' not in request.files:
        flash('No file selected', 'error')
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        # Add timestamp to avoid conflicts
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
        filename = timestamp + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        flash(f'File "{file.filename}" uploaded successfully', 'success')
    else:
        flash('Invalid file type. Please upload MIDI files only.', 'error')
    
    return redirect(url_for('index'))

@app.route('/train')
def train_page():
    """Training configuration page."""
    uploaded_files = []
    if os.path.exists(UPLOAD_FOLDER):
        uploaded_files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
    
    return render_template('train.html', uploaded_files=uploaded_files)

@app.route('/start_training', methods=['POST'])
def start_training():
    """Start model training in background thread."""
    global training_status
    
    if training_status['is_training']:
        flash('Training is already in progress', 'warning')
        return redirect(url_for('train_page'))
    
    selected_files = request.form.getlist('files')
    epochs = int(request.form.get('epochs', 50))
    sequence_length = int(request.form.get('sequence_length', 100))
    model_name = request.form.get('model_name', f'model_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    
    if not selected_files:
        flash('Please select at least one MIDI file for training', 'error')
        return redirect(url_for('train_page'))
    
    # Start training in background thread
    training_thread = threading.Thread(
        target=train_model_background,
        args=(selected_files, epochs, sequence_length, model_name)
    )
    training_thread.daemon = True
    training_thread.start()
    
    flash('Training started! Check the progress below.', 'info')
    return redirect(url_for('train_page'))

def train_model_background(selected_files, epochs, sequence_length, model_name):
    """Background function to train the model."""
    global training_status
    
    try:
        training_status.update({
            'is_training': True,
            'progress': 0,
            'current_epoch': 0,
            'total_epochs': epochs,
            'loss': 0,
            'message': 'Preparing training data...'
        })
        
        # Prepare file paths
        file_paths = [os.path.join(UPLOAD_FOLDER, f) for f in selected_files]
        
        # Initialize the generator
        generator = MIDILSTMGenerator(sequence_length=sequence_length)
        
        # Custom callback to update training status
        class TrainingCallback:
            def on_epoch_end(self, epoch, logs):
                training_status.update({
                    'current_epoch': epoch + 1,
                    'progress': int(((epoch + 1) / epochs) * 100),
                    'loss': logs.get('loss', 0),
                    'message': f'Training epoch {epoch + 1}/{epochs}'
                })
        
        callback = TrainingCallback()
        
        # Train the model
        generator.train(file_paths, epochs=epochs, callback=callback)
        
        # Save the model
        model_path = os.path.join(MODEL_FOLDER, f'{model_name}.h5')
        generator.save_model(model_path)
        
        # Save the tokenizer and other metadata
        metadata_path = os.path.join(MODEL_FOLDER, f'{model_name}_metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'note_to_int': generator.note_to_int,
                'int_to_note': generator.int_to_note,
                'sequence_length': generator.sequence_length,
                'vocab_size': generator.vocab_size
            }, f)
        
        training_status.update({
            'is_training': False,
            'progress': 100,
            'message': f'Training completed! Model saved as {model_name}.h5'
        })
        
    except Exception as e:
        logging.error(f"Training error: {str(e)}")
        training_status.update({
            'is_training': False,
            'progress': 0,
            'message': f'Training failed: {str(e)}'
        })

@app.route('/training_status')
def get_training_status():
    """API endpoint to get current training status."""
    return jsonify(training_status)

@app.route('/generate')
def generate_page():
    """Music generation page."""
    available_models = []
    if os.path.exists(MODEL_FOLDER):
        available_models = [f[:-3] for f in os.listdir(MODEL_FOLDER) if f.endswith('.h5')]
    
    return render_template('generate.html', available_models=available_models)

@app.route('/generate_music', methods=['POST'])
def generate_music():
    """Generate new music using trained model."""
    model_name = request.form.get('model')
    length = int(request.form.get('length', 200))
    temperature = float(request.form.get('temperature', 1.0))
    
    if not model_name:
        flash('Please select a model', 'error')
        return redirect(url_for('generate_page'))
    
    try:
        # Load the model and metadata
        model_path = os.path.join(MODEL_FOLDER, f'{model_name}.h5')
        metadata_path = os.path.join(MODEL_FOLDER, f'{model_name}_metadata.pkl')
        
        if not os.path.exists(model_path) or not os.path.exists(metadata_path):
            flash('Model files not found', 'error')
            return redirect(url_for('generate_page'))
        
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        # Initialize generator and load model
        generator = MIDILSTMGenerator(sequence_length=metadata['sequence_length'])
        generator.note_to_int = metadata['note_to_int']
        generator.int_to_note = metadata['int_to_note']
        generator.vocab_size = metadata['vocab_size']
        generator.load_model(model_path)
        
        # Generate music
        generated_notes = generator.generate_music(length=length, temperature=temperature)
        
        # Create output filename
        output_filename = f'generated_{model_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.mid'
        output_path = os.path.join(GENERATED_FOLDER, output_filename)
        
        # Convert to MIDI and save
        generator.notes_to_midi(generated_notes, output_path)
        
        flash(f'Music generated successfully! File: {output_filename}', 'success')
        
    except Exception as e:
        logging.error(f"Generation error: {str(e)}")
        flash(f'Generation failed: {str(e)}', 'error')
    
    return redirect(url_for('generate_page'))

@app.route('/download/<filename>')
def download_file(filename):
    """Download generated MIDI file."""
    try:
        return send_file(
            os.path.join(GENERATED_FOLDER, filename),
            as_attachment=True,
            download_name=filename
        )
    except Exception as e:
        flash('File not found', 'error')
        return redirect(url_for('index'))

@app.route('/play/<filename>')
def play_file(filename):
    """Serve MIDI file for web playback."""
    try:
        return send_file(
            os.path.join(GENERATED_FOLDER, filename),
            mimetype='audio/midi'
        )
    except Exception as e:
        return jsonify({'error': 'File not found'}), 404

@app.route('/delete_file/<file_type>/<filename>', methods=['POST'])
def delete_file(file_type, filename):
    """Delete uploaded or generated file."""
    try:
        if file_type == 'upload':
            filepath = os.path.join(UPLOAD_FOLDER, filename)
        elif file_type == 'generated':
            filepath = os.path.join(GENERATED_FOLDER, filename)
        elif file_type == 'model':
            # Delete both model and metadata files
            model_path = os.path.join(MODEL_FOLDER, f'{filename}.h5')
            metadata_path = os.path.join(MODEL_FOLDER, f'{filename}_metadata.pkl')
            if os.path.exists(model_path):
                os.remove(model_path)
            if os.path.exists(metadata_path):
                os.remove(metadata_path)
            flash(f'Model "{filename}" deleted successfully', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid file type', 'error')
            return redirect(url_for('index'))
        
        if os.path.exists(filepath):
            os.remove(filepath)
            flash(f'File "{filename}" deleted successfully', 'success')
        else:
            flash('File not found', 'error')
            
    except Exception as e:
        logging.error(f"Delete error: {str(e)}")
        flash(f'Failed to delete file: {str(e)}', 'error')
    
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
