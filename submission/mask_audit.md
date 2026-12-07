# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Với mode `decision`, chỉ 37/1194 token (3.1%) được tính loss: đúng lời gọi `assign_vehicle` của quyết định thứ 3 cùng token dừng `<|im_end|>`; system prompt, câu hỏi của người dùng, các lượt gọi tool trước đó và mọi `<tool_response>` đều chỉ là context (khối `<think>` rỗng cũng không mang loss vì nó thuộc generation prompt do template tự viết). Tool result không được tính loss vì đó là dữ liệu do database trả về chứ không phải lời model cần nói; nếu train lên nó, model sẽ học cách tự bịa kết quả tool thay vì gọi tool rồi đọc kết quả thật. Với mode `everything`, 100% token (1194) mang loss, tool result cũng bị tính, và phần lớn gradient đi vào việc học thuộc system prompt và schema vốn không đổi, nên loss giảm đẹp mà không phản ánh khả năng ra quyết định. Mode `all-assistant` (106 token) còn chấm cả hai lượt trước, nhưng các lượt đó trong text train không có khối `<think>` rỗng như lúc inference. Kiểm tra `1/4` cho thấy đúng điều này: render cả trajectory thành một dòng thì chỉ lượt cuối có prefix giống lúc inference, nên dữ liệu được tách mỗi quyết định một dòng, và prompt lúc chấm là prefix của text lúc train (True).
