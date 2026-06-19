## Common Authentication Errors

### 401 Unauthorized
Possible causes:
* Invalid API key
* Expired token
* Missing Authorization header
Required format:
Authorization: Bearer YOUR_API_KEY

### 403 Forbidden
Possible causes:
* Account restrictions
* Insufficient permissions

### 429 Too Many Requests
You have exceeded your API rate limit.

## Recommended Actions
1. Verify API credentials.
2. Confirm environment variables are loaded.
3. Check request headers.
4. Review API dashboard logs.
5. Retry after waiting 60 seconds.

## Sample Request
GET /api/v1/users
Headers:
Authorization: Bearer API_KEY
Content-Type: application/json