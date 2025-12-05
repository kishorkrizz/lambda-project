import json
import boto3
import os

# Initialize clients
s3_client = boto3.client('s3')
bedrock_client = boto3.client('bedrock-runtime', region_name=os.environ.get('AWS_REGION', 'us-east-1'))

def lambda_handler(event, context):
    print("Event received:", json.dumps(event))
    
    # 1. Parse S3 Event details
    try:
        source_bucket = event['Records'][0]['s3']['bucket']['name']
        file_key = event['Records'][0]['s3']['object']['key']
        print(f"Processing file: {file_key} from bucket: {source_bucket}")
    except KeyError:
        return {'statusCode': 400, 'body': 'Invalid S3 Event Structure'}

    # 2. Read the file content from S3
    try:
        response = s3_client.get_object(Bucket=source_bucket, Key=file_key)
        file_content = response['Body'].read().decode('utf-8')
    except Exception as e:
        print(f"Error reading S3 file: {str(e)}")
        return {'statusCode': 500, 'body': str(e)}

    # 3. Prepare Payload for Bedrock (Titan Model)
    prompt = f"Please provide a three-sentence summary of the following text:\n\n{file_content}"
    
    payload = {
        "inputText": prompt,
        "textGenerationConfig": {
            "maxTokenCount": 512,
            "stopSequences": [],
            "temperature": 0.7,
            "topP": 0.9
        }
    }

    # 4. Invoke Bedrock
    try:
        bedrock_response = bedrock_client.invoke_model(
            modelId='amazon.titan-text-express-v1',
            contentType='application/json',
            accept='application/json',
            body=json.dumps(payload)
        )
        
        response_body = json.loads(bedrock_response.get('body').read())
        summary_text = response_body['results'][0]['outputText']
        print("Summary generated successfully.")

    except Exception as e:
        print(f"Error invoking Bedrock: {str(e)}")
        return {'statusCode': 500, 'body': str(e)}

    # 5. Write Summary to Destination Bucket
    destination_bucket = "image-thumbnails-bucket-kishore" 
    destination_key = f"summary-{file_key}"

    try:
        s3_client.put_object(
            Bucket=destination_bucket,
            Key=destination_key,
            Body=summary_text
        )
        print(f"Summary saved to {destination_bucket}/{destination_key}")
    except Exception as e:
        print(f"Error writing to S3: {str(e)}")
        return {'statusCode': 500, 'body': str(e)}

    return {
        'statusCode': 200,
        'body': json.dumps('Summary generation complete!')
    }
