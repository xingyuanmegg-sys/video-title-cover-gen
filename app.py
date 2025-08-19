from flask import Flask, render_template, request, jsonify, send_from_directory
import os
from werkzeug.utils import secure_filename
from model import (
    VToDes,
    DesToTitle_Pega,
    DesToTitle_Bart,
    DesToTitle_TuneGPT2,
    coverGeneratorKeyFrameMethod,
    coverKeyFrameGen
)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULT_FOLDER'] = 'results'
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'mov', 'avi', 'mkv'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)

        try:
            # Step 1: Generate description and titles
            desc = VToDes.getBestFrameandDescription(upload_path)
            titles = {
                'pegasus': DesToTitle_Pega.genTitle(desc),
                'bart': DesToTitle_Bart.genTitleByBart(desc),
                'gpt2': DesToTitle_TuneGPT2.TitleGenerator().generate(description=desc)
            }

            # Step 2: Generate simple cover (for preview)
            simple_gen = coverGeneratorKeyFrameMethod.SimpleVideoCoverGenerator()
            simple_cover, simple_info = simple_gen.generate_cover(
                upload_path,
                os.path.join(app.config['RESULT_FOLDER'], f"simple_{filename.split('.')[0]}.jpg"))

            return jsonify({
                'status': 'titles_generated',
                'titles': titles,
                'description': desc,
                'preview_cover': f'/results/simple_{filename.split(".")[0]}.jpg',
                'simple_score': simple_info[0]['score'],
                'filename': filename
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    else:
        return jsonify({'error': 'File type not allowed'}), 400


@app.route('/generate_final', methods=['POST'])
def generate_final():
    data = request.json
    filename = data['filename']
    title_choice = data['title_choice']

    try:
        # Generate advanced cover with selected title
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        adv_gen = coverKeyFrameGen.AdvancedCoverGenerator()
        frames = adv_gen.extract_keyframes(video_path, num_frames=30)
        best_frame, best_info = adv_gen.select_best_cover(frames, title_choice)

        final_path = os.path.join(app.config['RESULT_FOLDER'], f"final_{filename.split('.')[0]}.jpg")
        best_frame.save(final_path)

        return jsonify({
            'status': 'complete',
            'final_cover': f'/results/final_{filename.split(".")[0]}.jpg',
            'final_score': best_info['final_score']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/results/<filename>')
def serve_result(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename)


if __name__ == '__main__':
    app.run(debug=True, port=5001)